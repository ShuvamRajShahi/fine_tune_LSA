"""
wazuh_common.py — Turn a window of Wazuh alerts into model input.

Used by the dataset builder and meant to be used by inference too, so the model always
sees alerts in exactly the format it was trained on.
"""

from datetime import datetime, timedelta, timezone
import gzip
import ipaddress
import json
from pathlib import Path
import re

BENIGN = "Benign"
ATTACKS = ["Brute Force", "Web Attack", "Privilege Abuse", "Malware"]
LABELS = [BENIGN] + ATTACKS

WINDOW_MINUTES = 5
MAX_GROUPS = 12         # alert groups shown per window
MAX_LOG_CHARS = 160     # length of the sample log line shown per group

SYSTEM = (
    "You are a security analyst. Given the Wazuh alerts from one machine during a short time "
    f"window, reply with exactly one status ({', '.join(repr(l) for l in LABELS)}), then the "
    "severity, a short reason and a recommended action."
)

# Candidates only: Masker checks that each match is a real address
IP_ADDRESS = re.compile(
    r"(?<![\w.:])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}(?![\w:])"
    r"|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"
)
LOG_TIME = re.compile(r"([A-Z][a-z]{2} +\d+ \d\d:\d\d:\d\d) |(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d)")
IGNORED_GROUPS = {"sca"}    # configuration audits: bursts of results unrelated to activity
SYSLOG_HEADER = re.compile(r"^[A-Z][a-z]{2} +\d+ \d\d:\d\d:\d\d \S+ ")
PROCESS_ID = re.compile(r"\[\d+\]")
LOG_DATE = re.compile(
    r"\[?\d{1,2}/[A-Z][a-z]{2}/\d{4}:\d\d:\d\d:\d\d(?: [+-]\d{4})?\]?"
    r"|\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?"
    r"|audit\(\d+\.\d+:\d+\):"
)


# ---------- READING ----------
def windows_event(alert: dict) -> dict:
    """The Windows event header, or {} for alerts from other systems."""
    return ((alert.get("data") or {}).get("win") or {}).get("system") or {}


def alert_time(alert: dict) -> datetime:
    """
    When the event happened, in the time zone of the alert's timestamp.

    `timestamp` is when the Wazuh server received the event, which can be many minutes later
    if the agent was offline. The log line's own time is used when it has one. It carries no
    time zone, so it is read as local time, or as UTC if that is the only way it fits.
    """
    received = datetime.fromisoformat(alert["timestamp"])
    slack = timedelta(minutes=1)        # allowed clock difference between machines
    try:
        if system_time := windows_event(alert).get("systemTime"):
            return min(received, datetime.fromisoformat(system_time).astimezone(received.tzinfo))
        match = LOG_TIME.match(alert.get("full_log") or "")
        if not match:
            return received
        if match[1]:
            logged = datetime.strptime(f"{received.year} {match[1]}", "%Y %b %d %H:%M:%S")
            if logged - received.replace(tzinfo=None) > timedelta(days=1):
                logged = logged.replace(year=received.year - 1)     # logged before New Year
        else:
            logged = datetime.fromisoformat(match[2])
    except ValueError:
        return received
    as_utc = logged.replace(tzinfo=timezone.utc).astimezone(received.tzinfo)
    as_local = logged.replace(tzinfo=received.tzinfo)
    fits = [t for t in (as_utc, as_local) if t <= received + slack]
    return min(received, max(fits)) if fits else received


def load_alerts(paths: list) -> tuple:
    """Read .json / .json.gz files or folders of them. Returns (alerts by time, bad line count)."""
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.name.endswith((".json", ".json.gz")))
        else:
            files.append(path)

    alerts, bad = {}, 0
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    alert = json.loads(line)
                    alert_time(alert)
                    if IGNORED_GROUPS & set(alert["rule"].get("groups", [])):
                        continue
                    # The live file and the dated archive can hold the same alert twice
                    alerts[(alert["id"], alert["rule"]["id"], alert["agent"]["id"])] = alert
                except (ValueError, KeyError, TypeError):
                    bad += 1
    return sorted(alerts.values(), key=alert_time), bad


# ---------- RENDERING ----------
class Masker:
    """
    Replace IP addresses and the host name with placeholders.

    Lab attacks usually come from one address, so with real addresses the model could learn
    "this IP = attack". `restore` puts the real addresses back into the model's answer.
    """

    def __init__(self, hosts=()):
        self.ips = {}
        self.hosts = sorted({h for h in hosts if h}, key=len, reverse=True)

    def mask(self, text: str) -> str:
        for host in self.hosts:
            text = re.sub(rf"(?<![\w.-]){re.escape(host)}(?![\w-])", "HOST", text)
        return IP_ADDRESS.sub(self._placeholder, text)

    def _placeholder(self, match) -> str:
        try:
            address = ipaddress.ip_address(match[0])
        except ValueError:
            return match[0]                 # e.g. a clock time or a version number
        if address.is_loopback or address.is_unspecified:
            return match[0]                 # same on every machine, and meaningful
        return self.ips.setdefault(match[0], f"IP-{len(self.ips) + 1}")

    def restore(self, text: str) -> str:
        real = {name: ip for ip, name in self.ips.items()}
        return re.sub(r"IP-\d+", lambda m: real.get(m[0], m[0]), text)


def clean_log(text: str) -> str:
    """Remove dates and process ids, which carry no meaning the model should learn."""
    text = SYSLOG_HEADER.sub("", text)
    text = PROCESS_ID.sub("", LOG_DATE.sub("", text))
    return " ".join(text.split())


def group_alerts(alerts: list, window_start: datetime) -> list:
    """Merge repeated alerts, so 48 failed logins become one line with a count."""
    groups = {}
    for alert in alerts:
        rule, data = alert["rule"], alert.get("data") or {}
        fields = {k: str(data[k]) for k in ("srcip", "srcuser", "dstuser") if data.get(k)}
        # Different commands stay separate, so one odd command is not hidden among routine ones
        key = (rule["id"], data.get("command"), *sorted(fields.items()))
        offset = int((alert_time(alert) - window_start).total_seconds())
        if key not in groups:
            groups[key] = {
                "rule": rule["id"], "level": int(rule["level"]),
                "description": rule.get("description", ""), "rule_groups": rule.get("groups", []),
                "fields": fields, "count": 0, "first": offset,
                "log": clean_log(alert.get("full_log") or windows_event(alert).get("message") or ""),
            }
        groups[key]["count"] += 1
        groups[key]["last"] = offset
    return list(groups.values())


def render_window(alerts: list, window_start: datetime) -> tuple:
    """Return (user message, shown groups, masker) for one machine's alerts in one window."""
    hosts = {a["agent"].get("name") for a in alerts}
    hosts |= {(a.get("predecoder") or {}).get("hostname") for a in alerts}
    masker = Masker(hosts)

    groups = group_alerts(alerts, window_start)
    shown = sorted(groups, key=lambda g: (-g["level"], -g["count"], g["first"]))[:MAX_GROUPS]
    shown.sort(key=lambda g: g["first"])

    clock = lambda s: f"{s // 60:02d}:{s % 60:02d}"
    lines = [f"Analyse these Wazuh alerts ({len(alerts)} alerts in {WINDOW_MINUTES} minutes):"]
    for g in shown:
        when = clock(g["first"])
        if g["last"] != g["first"]:
            when += "-" + clock(g["last"])
        fields = "".join(f" {k}={v}" for k, v in g["fields"].items())
        log = g["log"][:MAX_LOG_CHARS]
        lines.append(masker.mask(
            f"{when} x{g['count']} rule {g['rule']} level {g['level']} \"{g['description']}\"{fields} | {log}"
        ))
    if len(groups) > len(shown):
        lines.append(f"({len(groups) - len(shown)} more alert groups with lower priority not shown)")
    return "\n".join(lines), shown, masker


def to_messages(user_text: str, answer: str = None) -> list:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages
