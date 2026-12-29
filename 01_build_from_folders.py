"""
01_build_from_folders.py — Build Train/Valid/Test Dataset from Folder-Organized CSVs

Improvements:
1. Smarter attack classification in map_folder():
   - Properly categorizes Mirai and flood-based attacks under "DDoS Attack".
   - Handles brute force / dictionary variations cleanly.
   - Categorizes reconnaissance, scans, injections, and MITM under "Other Attack".
2. Leak-free splitting: train/valid/test never share a capture file. Folders with too few
   files are cut into contiguous blocks instead, with unused gap rows between the blocks.
3. Exact class balance (train=3000/class, valid=400/class, test=500/class), no duplicate rows.
4. Clean integer and float formatting for network features (more natural for LLMs).
5. Drops the capture window size (Number) and every column it can be recomputed from.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

# ---------- SETTINGS ----------
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "CSV"
OUT = Path("data")

# Rows per class in each split
CAP = {"train": 3000, "valid": 400, "test": 500}
SEED = 42
WORKERS = 4         # files read at the same time

# Folders with at least this many files are split by whole file, others by contiguous block
MIN_FILES_FOR_FILE_SPLIT = 3
HOLDOUT = 0.1       # share of files (or rows) for valid, and the same again for test
GAP = 0.01          # share of rows discarded between neighbouring blocks

# Number is the capture window size (100 packets for floods, 10 for everything else), so it
# reveals the class without describing the traffic. Tot sum = AVG * Number and
# x_count = x_flag_number * Number, so keeping those would let the model recover it.
DROP_FEATURES = {"number", "tot sum", "ack_count", "syn_count", "fin_count", "rst_count"}

NON_FEATURES = {"label", "class", "attack_type", "frame.time", "ip.src", "ip.dst"}

LABELS = ["Benign Status", "DDoS Attack", "Dictionary Attack", "Other Attack"]


# ---------- FOLDER MAPPING ----------
def map_folder(name: str):
    """
    Map folder name to (broad_class, detailed_type).
    Handles Edge-IIoTset, CIC-IDS, BoT-IoT, and custom naming conventions.
    """
    n = name.lower().replace("-", "_").replace(" ", "_")
    pretty = name.replace("-", " ").replace("_", " ").strip()

    # 1. Benign / Normal Traffic
    if n.startswith("benign") or "normal" in n:
        return "Benign Status", "normal traffic"

    # 2. DDoS & DoS (including Mirai floods, SYN, UDP, ICMP, HTTP floods)
    if (
        n.startswith("ddos")
        or n.startswith("dos")
        or "mirai" in n
        or "flood" in n
        or "slowloris" in n
    ):
        return "DDoS Attack", pretty

    # 3. Dictionary & Brute Force
    if (
        n.startswith("dictionary")
        or "brute" in n
        or "password" in n
        or "login" in n
    ):
        return "Dictionary Attack", "password guessing"

    # 4. Other Attacks (Scanning, Reconnaissance, Injection, MITM, Ransomware)
    return "Other Attack", pretty


def format_val(v: float) -> str:
    """Format numeric values cleanly for language model tokens."""
    if abs(v - round(v)) < 1e-6 and abs(v) < 1e9:
        return str(int(round(v)))
    if abs(v) >= 1e5 or (0 < abs(v) < 1e-4):
        return f"{v:.4g}"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def load_features(path: Path) -> pd.DataFrame:
    """Read one CSV and keep only the numeric columns the model may see."""
    # Some captures end in a cut-off row: report and drop it rather than pad it with zeros
    df = pd.read_csv(path, engine="pyarrow", on_bad_lines="warn")
    skip = NON_FEATURES | DROP_FEATURES
    df = df.drop(columns=[c for c in df.columns if str(c).strip().lower() in skip])
    return df.select_dtypes("number").replace([np.inf, -np.inf], np.nan).fillna(0)


def plan_split(files: list, rng: random.Random) -> list:
    """Return (file, split, start, end) tuples; start/end are fractions of the file's rows."""
    if len(files) >= MIN_FILES_FOR_FILE_SPLIT:
        order = list(files)
        rng.shuffle(order)
        k = max(1, round(len(order) * HOLDOUT))
        return [(f, "test" if i < k else "valid" if i < 2 * k else "train", 0.0, 1.0)
                for i, f in enumerate(order)]
    valid_start, test_start = 1 - 2 * HOLDOUT, 1 - HOLDOUT
    return [part for f in files for part in (
        (f, "train", 0.0, valid_start - GAP),
        (f, "valid", valid_start, test_start - GAP),
        (f, "test", test_start, 1.0),
    )]


def sample_file(path: Path, parts: list) -> tuple:
    """Load one file and sample each (split, start, end, count) part. Returns (columns, samples)."""
    df = load_features(path)
    samples = []
    for split, start, end, count in parts:
        part = df.iloc[int(len(df) * start):int(len(df) * end)]
        samples.append((split, part.sample(n=min(count, len(part)), random_state=SEED)))
    return list(df.columns), samples


def share(total: int, parts: int, index: int) -> int:
    """Divide total into equal integer parts, giving the remainder to the first ones."""
    return total // parts + (1 if index < total % parts else 0)


def main():
    if not ROOT.exists():
        sys.exit(f"Root path not found: {ROOT.resolve()}\nPass the folder path: python 01_build_from_folders.py <path_to_folders>")

    folders = [p for p in sorted(ROOT.iterdir()) if p.is_dir() and list(p.rglob("*.csv"))]
    if not folders:
        sys.exit(f"No folders containing CSVs found in: {ROOT.resolve()}")

    mapping = {f: map_folder(f.name) for f in folders}
    folders_per_class = {l: sum(1 for v in mapping.values() if v[0] == l) for l in LABELS}
    print("Folders found per class:", folders_per_class)

    for l in ["Benign Status", "DDoS Attack"]:
        if folders_per_class.get(l, 0) == 0:
            print(f"WARNING: Class '{l}' has 0 matching folders. Check your folder names.")

    rng = random.Random(SEED)
    rows = {"train": [], "valid": [], "test": []}
    feature_cols = None
    seen_texts = set()          # an identical flow is used once, in one split only
    folder_index = {l: 0 for l in LABELS}

    for folder in folders:
        label, sub = mapping[folder]
        idx = folder_index[label]
        folder_index[label] += 1
        files = sorted(folder.rglob("*.csv"))
        quota = {s: share(CAP[s], folders_per_class[label], idx) for s in CAP}

        plan = plan_split(files, rng)
        sources = {s: sum(1 for p in plan if p[1] == s) for s in CAP}
        pools = {s: [] for s in CAP}

        parts_by_file = {}
        for path, split, start, end in plan:
            # Take spare rows so duplicates can be skipped without missing the quota
            count = 3 * (quota[split] // sources[split] + 1)
            parts_by_file.setdefault(path, []).append((split, start, end, count))

        with ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(sample_file, parts_by_file, parts_by_file.values()))

        for path, (columns, samples) in zip(parts_by_file, results):
            if feature_cols is None:
                feature_cols = columns
                print(f"  -> {len(feature_cols)} feature columns recorded")
            elif columns != feature_cols:
                print(f"  WARNING: columns differ in {path.name}; aligning to the first file")
            for split, sample in samples:
                pools[split].append(sample.reindex(columns=feature_cols, fill_value=0).to_numpy())

        taken = {}
        for split in CAP:
            candidates = [r for pool in pools[split] for r in pool]
            rng.shuffle(candidates)
            taken[split] = 0
            for vals in candidates:
                if taken[split] == quota[split]:
                    break
                text = ", ".join(f"{c}={format_val(v)}" for c, v in zip(feature_cols, vals))
                if text not in seen_texts:
                    seen_texts.add(text)
                    rows[split].append((label, sub, text))
                    taken[split] += 1
            if taken[split] < quota[split]:
                print(f"  WARNING: {folder.name} has only {taken[split]}/{quota[split]} {split} rows")

        method = "file" if len(files) >= MIN_FILES_FOR_FILE_SPLIT else "block"
        print(f"{folder.name:32s} -> {label:18s} files={len(files):2d} split by {method:5s} {taken}")

    # ---------- WRITE BALANCED SPLITS ----------
    SYSTEM = (
        "You are a network security analyst. Given numeric network-flow features, reply with "
        f"exactly one status ({', '.join(repr(l) for l in LABELS)}) followed by the traffic type."
    )

    OUT.mkdir(exist_ok=True)
    print("\nWriting balanced JSONL datasets:")
    for split, items in rows.items():
        rng.shuffle(items)
        seen = {l: sum(1 for item in items if item[0] == l) for l in LABELS}

        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for l, sub, text in items:
                fh.write(json.dumps({"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Classify this network flow:\n" + text},
                    {"role": "assistant", "content": f"{l}. Type: {sub}"},
                ]}) + "\n")
        print(f"  {split:6s}: {len(items):5d} total  | {seen}")

    (OUT / "system_prompt.txt").write_text(SYSTEM, encoding="utf-8")
    (OUT / "feature_cols.json").write_text(json.dumps(feature_cols), encoding="utf-8")
    print(f"\nDone! Feature schema and datasets written to '{OUT.resolve()}'.")


if __name__ == "__main__":
    main()
