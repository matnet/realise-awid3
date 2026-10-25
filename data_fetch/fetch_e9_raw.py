#!/usr/bin/env python3
"""
REALISE v2 — Phase 1 data fetch for E9' (chronological block split).

Stream-downloads the 5 AWID3 management-frame attack folders from Kaggle
(suumia/awid3-dataset), one CSV at a time:
  download -> extract needed columns (raw, unscaled) -> parquet -> delete CSV.
Resumable: files whose parquet already exists are skipped.

Kept per row: 15 REALISE features + positional artefacts (frame.number,
frame.time_relative) for the 2x2 leakage control + frame.time_epoch (ORDERING
ONLY, never a feature) + Label + file_idx + row_in_file.

Folder names fixed 24 Oct 2026 (old script used 5.ReAssoc / 12.Rogue_AP /
13.Evil_Twin, which do not exist on Kaggle).
"""
import os, subprocess, sys, time, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "data" / "tmp_dl"
OUT = ROOT / "data" / "e9_raw"
LOG = ROOT / "logs" / "fetch_e9_raw.log"
KAGGLE = os.environ.get("KAGGLE_BIN", "kaggle")
DATASET = "suumia/awid3-dataset"

CATS = [  # (kaggle folder, file prefix, n_files)
    ("1.Deauth", "Deauth", 33),
    ("2.Disas", "Disas", 41),
    ("3.(Re)Assoc", "(Re)Assoc", 37),
    ("4.Rogue_AP", "RogueAP", 40),
    ("12.Evil_Twin", "Evil_Twin", 76),
]

FEATURES = [
    "frame.len", "frame.time_delta", "frame.time_delta_displayed",
    "radiotap.datarate", "radiotap.dbm_antsignal", "radiotap.timestamp.ts",
    "wlan.duration", "wlan.fc.subtype", "wlan_radio.duration",
    "wlan_radio.data_rate", "wlan_radio.end_tsf", "wlan_radio.signal_dbm",
    "wlan_radio.start_tsf", "wlan_radio.phy", "wlan_radio.timestamp",
]
EXTRA = ["frame.number", "frame.time_relative", "frame.time_epoch", "wlan.fc.type", "Label"]
COLS = FEATURES + EXTRA


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def fetch(folder, prefix, i):
    out = OUT / folder / f"{i:03d}.parquet"
    if out.exists():
        return "SKIP"
    out.parent.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    fname = f"{prefix}_{i}.csv"
    local = TMP / fname
    existing = ROOT / "data" / "raw" / folder / fname  # Deauth_0 / Disas_0 already present
    src = existing if existing.exists() else local
    if not src.exists():
        for attempt in range(4):
            r = subprocess.run([KAGGLE, "datasets", "download", DATASET,
                                "--file", f"CSV/{folder}/{fname}", "-p", str(TMP), "--quiet"],
                               capture_output=True, text=True, timeout=600)
            zipped = TMP / (fname + ".zip")
            if zipped.exists():
                subprocess.run(["unzip", "-o", "-q", str(zipped), "-d", str(TMP)], check=True)
                zipped.unlink()
            if local.exists():
                break
            wait = 30 * (attempt + 1)
            log(f"  retry {folder}/{fname} in {wait}s: {(r.stderr or r.stdout)[-200:]!r}")
            time.sleep(wait)
        else:
            return "FAIL"
    df = pd.read_csv(src, encoding="ISO-8859-1", low_memory=False,
                     usecols=lambda c: c in COLS)
    missing = [c for c in COLS if c not in df.columns]
    for c in missing:
        df[c] = pd.NA
    df = df[COLS]
    for c in COLS:
        if c != "Label":
            df[c] = pd.to_numeric(df[c].replace("?", pd.NA), errors="coerce")
    df["file_idx"] = i
    df["row_in_file"] = range(len(df))
    df["attack_folder"] = folder
    df.to_parquet(out, index=False)
    labels = df["Label"].value_counts().to_dict()
    if src == local:
        local.unlink()
    log(f"OK {folder}/{fname} rows={len(df)} missing_cols={missing} labels={labels}")
    return "OK"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    stats = {"OK": 0, "SKIP": 0, "FAIL": 0}
    fails = []
    total = sum(n for _, _, n in CATS)
    done = 0
    for folder, prefix, n in CATS:
        for i in range(n):
            try:
                s = fetch(folder, prefix, i)
            except Exception as e:
                s = "FAIL"
                log(f"ERR {folder}/{prefix}_{i}: {e}")
            stats[s] += 1
            if s == "FAIL":
                fails.append(f"{folder}/{prefix}_{i}")
            done += 1
            if s == "OK":
                time.sleep(2)  # Kaggle rate limit
            if done % 10 == 0:
                log(f"PROGRESS {done}/{total} {stats}")
    log(f"DONE {stats} fails={fails}")
    (ROOT / "data" / "e9_raw" / "_fetch_summary.json").write_text(
        json.dumps({"stats": stats, "fails": fails}, indent=2))


if __name__ == "__main__":
    main()
