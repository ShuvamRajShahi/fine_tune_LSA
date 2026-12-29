"""
01_build_from_wazuh.py — Build Train/Valid/Test data from Wazuh alerts and an attack log

    python 01_build_from_wazuh.py --alerts ../wazuh_logs --attacks ../attack_log.csv

--alerts takes files (.json, .json.gz) or folders, e.g. a copy of /var/ossec/logs/alerts.
Times are when events happened, not when Wazuh received them (see alert_time).

attack_log.csv has one row per attack you ran:
    start,end,label,attacker_ip,target
    2026-12-30T14:00:00+05:45,2026-12-30T14:06:00+05:45,Brute Force,10.0.0.5,victim-vm
  label        Brute Force, Web Attack, Privilege Abuse or Malware, or Ignore to leave a period
               out of the data (testing, or activity nobody can explain)
  attacker_ip  may be empty (e.g. for attacks run on the victim itself); separate several with ;
  target       Wazuh agent name or id; * means every agent (only with Ignore)

How windows are labelled:
- Alerts are cut into fixed 5-minute windows per agent.
- A window is an attack if the target raised an alert during the attack. If attacker_ip is
  given, that alert must also mention it.
- With no attacker_ip, any alert from the target during the attack counts, so check those
  windows with --preview and avoid other activity on the target while you attack.
- Other windows during an attack, or soon after it, are discarded because their label is unclear.
- Everything else is Benign. An attack missing from the log is therefore taught as Benign!

Splits never share an attack session, or a calendar day of benign activity.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import re
import sys

from wazuh_common import (
    ATTACKS, BENIGN, LABELS, SYSTEM, WINDOW_MINUTES, alert_time, load_alerts, render_window, to_messages,
)

# ---------- SETTINGS ----------
SEED = 42
HOLDOUT = 0.15                      # share of sessions for valid, and the same again for test
MIN_GROUPS_TO_SPLIT = 3             # a class needs this many sessions to appear in every split
RECOMMENDED_SESSIONS = 10
IGNORE = "Ignore"
LATE_ALERTS = timedelta(seconds=30)     # alerts this long after an attack still belong to it
AFTERMATH = timedelta(minutes=10)       # not used as Benign for this long after an attack
WINDOW = timedelta(minutes=WINDOW_MINUTES)

ACTIONS = {
    "Brute Force": "Block {source} and check for a successful login from it.",
    "Web Attack": "Block {source} and review the web server logs for successful requests.",
    "Privilege Abuse": "Confirm the change with the account owner and revert it if it was not authorised.",
    "Malware": "Isolate the machine, quarantine the file and run a full scan.",
}
LOGIN_WORKED_ACTION = (
    "Block {source}, reset the account's password, end its sessions and check what was done after the login."
)


# ---------- ATTACK LOG ----------
def load_attacks(path: Path, default_tz) -> list:
    """Read and validate attack_log.csv. Stops on any bad row, since it would mislabel data."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"start", "end", "label", "attacker_ip", "target"} - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"{path}: missing columns: {', '.join(sorted(missing))}")
        raw = [(reader.line_num, {k: (v or "").strip() for k, v in r.items() if k}) for r in reader]

    names = {l.lower(): l for l in [*ATTACKS, IGNORE]}
    attacks, errors = [], []
    for line, r in raw:
        if not any(r.values()):
            continue
        try:
            start, end = (datetime.fromisoformat(r[k]) for k in ("start", "end"))
        except ValueError:
            errors.append(f"line {line}: start/end must look like 2026-12-30T14:00:00+05:45")
            continue
        if start.tzinfo is None or end.tzinfo is None:
            print(f"NOTE: attack log line {line} has no time zone; using the alerts' zone ({default_tz})")
            start, end = (t if t.tzinfo else t.replace(tzinfo=default_tz) for t in (start, end))
        if end <= start:
            errors.append(f"line {line}: end must be after start")
        if r["label"].lower() not in names:
            errors.append(f"line {line}: unknown label '{r['label']}' (use: {', '.join([*ATTACKS, IGNORE])})")
        if not r["target"]:
            errors.append(f"line {line}: target is empty")
        if r["target"] == "*" and r["label"].lower() != IGNORE.lower():
            errors.append(f"line {line}: target * is only allowed with {IGNORE}")
        attacks.append({"line": line, "start": start, "end": end, "ips": [ip.strip() for ip in r["attacker_ip"].split(";") if ip.strip()],
                        "target": r["target"].lower(), "label": names.get(r["label"].lower())})
    if errors:
        sys.exit(f"Fix {path} first:\n  " + "\n  ".join(errors))
    return attacks


def mentions(alert: dict, ip: str) -> bool:
    return re.search(rf"(?<![\w.:]){re.escape(ip)}(?![\w.:])", json.dumps(alert)) is not None


def is_target(agent: dict, attack: dict) -> bool:
    return attack["target"] in ("*", agent["id"].lower(), agent.get("name", "").lower())


def is_evidence(alert: dict, attack: dict) -> bool:
    """Did this alert come from this attack?"""
    return (
        is_target(alert["agent"], attack)
        and attack["start"] <= alert_time(alert) <= attack["end"] + LATE_ALERTS
        and (not attack["ips"] or any(mentions(alert, ip) for ip in attack["ips"]))
    )


# ---------- ANSWERS ----------
def write_answer(label: str, shown: list, masker, attack: dict = None) -> str:
    """Build the target answer using only facts that are visible in the model's input."""
    if label == BENIGN:
        top = max(shown, key=lambda g: (g["count"], g["level"]))
        return (f"{BENIGN}. Severity: None. Reason: Only routine activity, mainly "
                f"{top['count']}x \"{masker.mask(top['description']).rstrip('.')}\". Action: None needed.")

    ips = attack["ips"]
    from_attacker = [g for g in shown if any(ip == g["fields"].get("srcip") or ip in g["log"] for ip in ips)]
    main = max(from_attacker or shown, key=lambda g: (g["level"], g["count"]))
    source = next((masker.ips[ip] for ip in ips if from_attacker and ip in masker.ips), None)

    login_worked = label == "Brute Force" and any(
        "authentication_success" in g["rule_groups"] for g in from_attacker)
    severity = "Critical" if login_worked or label == "Malware" else "High"
    reason = f"{main['count']}x \"{masker.mask(main['description']).rstrip('.')}\""
    if source:
        reason += f" from {source}"
    if login_worked:
        reason += ", followed or accompanied by a successful login from the same address"
    action = LOGIN_WORKED_ACTION if login_worked else ACTIONS[label]
    action = action.format(source=source or "the source address")
    return f"{label}. Severity: {severity}. Reason: {reason}. Action: {action}"


# ---------- EXAMPLES ----------
def build_examples(alerts: list, attacks: list) -> tuple:
    """Label every window. Returns (examples, discard reasons, attack log lines that matched)."""
    windows = defaultdict(list)
    for alert in alerts:
        t = alert_time(alert)
        start = datetime.fromtimestamp(
            t.timestamp() // WINDOW.total_seconds() * WINDOW.total_seconds(), tz=t.tzinfo)
        windows[(alert["agent"]["id"], start)].append(alert)

    examples, dropped = [], Counter()
    for (agent, start), group in sorted(windows.items(), key=lambda w: (w[0][1], w[0][0])):
        end = start + WINDOW
        if any(a["label"] == IGNORE and a["start"] < end and start < a["end"]
               and is_target(group[0]["agent"], a) for a in attacks):
            dropped["marked Ignore in the attack log"] += 1
            continue
        near = [a for a in attacks if a["label"] != IGNORE and a["start"] < end and start < a["end"] + AFTERMATH]
        hits = [a for a in near if any(is_evidence(x, a) for x in group)]

        if len({a["label"] for a in hits}) > 1:
            dropped["two attack types at once"] += 1
            continue
        if near and not hits:
            dropped["during or soon after an attack, but no alert from it"] += 1
            continue

        text, shown, masker = render_window(group, start)
        attack = hits[0] if hits else None
        label = attack["label"] if attack else BENIGN
        examples.append({
            "label": label, "text": text, "answer": write_answer(label, shown, masker, attack),
            "sessions": [a["line"] for a in hits], "day": start.date().isoformat(),
        })

    # Identical inputs: keep one, or none if they have different labels
    labels_for = defaultdict(set)
    for e in examples:
        labels_for[e["text"]].add(e["label"])
    unique = {}
    for e in examples:
        if len(labels_for[e["text"]]) > 1:
            dropped["same alerts labelled both ways"] += 1
        elif e["text"] in unique:
            dropped["duplicate"] += 1
        else:
            unique[e["text"]] = e
    matched = {line for e in examples for line in e["sessions"]}
    return list(unique.values()), dropped, matched


def session_groups(examples: list) -> None:
    """Set e['group']: sessions sharing a window are joined, so they stay in one split."""
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for e in examples:
        for s in e["sessions"][1:]:
            parent[root(s)] = root(e["sessions"][0])
    for e in examples:
        e["group"] = root(e["sessions"][0]) if e["sessions"] else e["day"]


def split_examples(examples: list, rng: random.Random) -> dict:
    session_groups(examples)
    splits = {"train": [], "valid": [], "test": []}
    for label in LABELS:
        mine = [e for e in examples if e["label"] == label]
        groups = sorted({e["group"] for e in mine})
        unit = "days" if label == BENIGN else "sessions"
        if not groups:
            print(f"WARNING: {label}: no examples yet.")
            continue
        rng.shuffle(groups)
        if len(groups) < MIN_GROUPS_TO_SPLIT:
            print(f"WARNING: {label}: only {len(groups)} {unit}; need {MIN_GROUPS_TO_SPLIT}+ to "
                  "validate and test it. All of it goes to train.")
            k = 0
        else:
            k = max(1, round(len(groups) * HOLDOUT))
            if len(groups) < RECOMMENDED_SESSIONS and label != BENIGN:
                print(f"NOTE: {label}: {len(groups)} sessions; aim for {RECOMMENDED_SESSIONS}+.")
        where = {g: "test" if i < k else "valid" if i < 2 * k else "train" for i, g in enumerate(groups)}
        for e in mine:
            splits[where[e["group"]]].append(e)
    return splits


def main():
    parser = argparse.ArgumentParser(description="Build training data from Wazuh alerts.")
    parser.add_argument("--alerts", nargs="+", default=["../wazuh_logs"], help="files or folders")
    parser.add_argument("--attacks", type=Path, default=Path("../attack_log.csv"))
    parser.add_argument("--out", type=Path, default=Path("data_wazuh"))
    parser.add_argument("--benign-ratio", type=float, default=1.0,
                        help="max benign windows in train, as a multiple of attack windows (default 1.0)")
    parser.add_argument("--preview", type=int, default=0, metavar="N", help="print N examples per label")
    args = parser.parse_args()

    for path in [*map(Path, args.alerts), args.attacks]:
        if not path.exists():
            sys.exit(f"Not found: {path.resolve()}")

    alerts, bad = load_alerts(args.alerts)
    if not alerts:
        sys.exit("No valid alerts found.")
    agents = {a["agent"]["id"]: a["agent"].get("name", "") for a in alerts}
    first, last = (alert_time(a).isoformat(timespec="seconds") for a in (alerts[0], alerts[-1]))
    print(f"{len(alerts)} alerts, {first} to {last}")
    print("Agents:", ", ".join(f"{i}={n}" for i, n in sorted(agents.items())))
    if bad:
        print(f"WARNING: skipped {bad} unreadable lines")

    attacks = load_attacks(args.attacks, alert_time(alerts[-1]).tzinfo)
    sessions = [a for a in attacks if a["label"] != IGNORE]
    print(f"{len(sessions)} attack sessions and {len(attacks) - len(sessions)} ignored periods in the log")
    if not sessions:
        print("WARNING: no attacks listed, so EVERY window is labelled Benign.")

    examples, dropped, matched = build_examples(alerts, attacks)
    used = {line for e in examples for line in e["sessions"]}
    known = {x.lower() for item in agents.items() for x in item}
    for a in attacks:
        if a["target"] not in known | {"*"}:
            print(f"WARNING: attack log line {a['line']}: no alerts from an agent called '{a['target']}'")
        elif a["label"] == IGNORE:
            continue
        elif a["line"] in matched and a["line"] not in used:
            print(f"WARNING: attack log line {a['line']} ({a['label']}) looks identical to another "
                  "window, so it adds nothing. Vary the tool, speed or username.")
        elif a["line"] not in used:
            print(f"WARNING: attack log line {a['line']} ({a['label']}) matched no usable window. "
                  "Check its times and attacker_ip, and that Wazuh detected it.")

    rng = random.Random(SEED)
    splits = split_examples(examples, rng)

    benign = [e for e in splits["train"] if e["label"] == BENIGN]
    limit = round(args.benign_ratio * (len(splits["train"]) - len(benign)))
    if 0 < limit < len(benign):
        dropped["extra benign (see --benign-ratio)"] = len(benign) - limit
        splits["train"] = [e for e in splits["train"] if e["label"] != BENIGN] + rng.sample(benign, limit)

    for reason, n in dropped.items():
        print(f"Discarded {n} windows: {reason}")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        rng.shuffle(items)
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for e in items:
                fh.write(json.dumps({"messages": to_messages(e["text"], e["answer"])}) + "\n")
        print(f"  {name:6s}: {len(items):5d} windows  {dict(Counter(e['label'] for e in items))}")
    (args.out / "system_prompt.txt").write_text(SYSTEM, encoding="utf-8")
    print(f"Written to {args.out.resolve()}")

    for label in LABELS if args.preview else []:
        for e in [e for e in examples if e["label"] == label][:args.preview]:
            print(f"\n--- {label} ---\n{e['text']}\n=> {e['answer']}")


if __name__ == "__main__":
    main()
