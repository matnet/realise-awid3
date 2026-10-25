"""Stage 3 (25 Oct 2026): drop the 4 TSF hardware-clock fields -> data/processed_11/ (11 features).
Same rows, split and folds as data/processed/. StandardScaler is per-column, so the remaining
columns are unchanged. Filenames kept for code compatibility."""
import json, shutil
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "data" / "processed", ROOT / "data" / "processed_11"
TSF = ["radiotap.timestamp.ts", "wlan_radio.timestamp", "wlan_radio.start_tsf", "wlan_radio.end_tsf"]
DST.mkdir(parents=True, exist_ok=True)
for f in ("awid3_mgmt_15feat.parquet", "awid3_mgmt_15feat_test.parquet"):
    pd.read_parquet(SRC / f).drop(columns=TSF).to_parquet(DST / f, index=False)
names = [n for n in json.load(open(SRC / "feature_names.json")) if n not in TSF]
assert len(names) == 11, names
json.dump(names, open(DST / "feature_names.json", "w"))
shutil.copy2(SRC / "folds.json", DST / "folds.json")
(DST / "README.txt").write_text("Same rows/folds as data/processed; 4 TSF hardware-clock features dropped.\n")
print("processed_11 written:", names)
