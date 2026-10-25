#!/usr/bin/env python3
"""
REALISE Agent 2: Preprocessing Engineer
Loads 227 AWID3 CSV files, merges into 4-class, filters MAC/PHY features,
removes leakage, cleans, encodes, and creates train/test/CV splits.

4-Class Merge:
  - Normal (all Normal labels)
  - Flooding (Deauth + Disas)
  - State ((Re)Assoc)
  - Impersonation (Rogue_AP + Evil_Twin)

Outputs:
  - data/processed/awid3_4class.parquet (full merged dataset)
  - data/splits/train.parquet, test.parquet
  - data/splits/fold_*.parquet (5-fold CV)
  - preprocessing_log.md

NOTE (release): original run (20 Jun 2026) read locally renamed folders Deauth/, Disas/, ReAssoc/,
Rogue_AP/, Evil_Twin/ under RAW_DIR. With the Kaggle mirror (suumia/awid3-dataset) create these
folders (or symlinks) pointing at 1.Deauth, 2.Disas, 3.(Re)Assoc, 4.Rogue_AP, 12.Evil_Twin.
Known properties (reported in README): near-constant features (<=5 unique values) are dropped;
missing values are median-imputed on the full dataset BEFORE the train/test split; unknown labels
are mapped to Normal. Only data/stage1/awid3_4class.parquet is used downstream.
"""
import pandas as pd
import numpy as np
import os, glob, json, time
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ============================================================
# CONFIGURATION
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = os.environ.get("AWID3_RAW_DIR", str(ROOT / "data" / "raw"))
PROCESSED_DIR = str(ROOT / "data" / "stage1")
SPLITS_DIR = str(ROOT / "data" / "stage1_splits")
REPORT_DIR = str(ROOT / "logs")
RANDOM_SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(SPLITS_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ============================================================
# 1. FEATURE DEFINITIONS
# ============================================================

# MAC/PHY features to KEEP (from features.txt analysis)
MAC_PHY_FEATURES = [
    "frame.encap_type", "frame.len", "frame.number",
    "frame.time_delta", "frame.time_delta_displayed",
    "frame.time_relative",
    "radiotap.channel.flags.cck", "radiotap.channel.flags.ofdm",
    "radiotap.channel.freq", "radiotap.datarate", "radiotap.dbm_antsignal",
    "radiotap.length", "radiotap.present.tsft",
    "radiotap.rxflags", "radiotap.timestamp.ts",
    "wlan.duration",
    "wlan.fc.ds", "wlan.fc.frag", "wlan.fc.order",
    "wlan.fc.moredata", "wlan.fc.protected", "wlan.fc.pwrmgt",
    "wlan.fc.type", "wlan.fc.retry", "wlan.fc.subtype",
    "wlan.fcs.bad_checksum", "wlan.fixed.beacon",
    "wlan.fixed.capabilities.ess", "wlan.fixed.capabilities.ibss",
    "wlan.fixed.reason_code", "wlan.fixed.timestamp",
    "wlan_radio.duration", "wlan_radio.channel",
    "wlan_radio.data_rate", "wlan_radio.end_tsf",
    "wlan_radio.frequency", "wlan_radio.signal_dbm",
    "wlan_radio.start_tsf", "wlan_radio.phy",
    "wlan_radio.timestamp",
    "wlan.tag", "wlan.tag.length",
    "wlan.rsn.capabilities.mfpc",
    "wlan_rsna_eapol.keydes.msgnr",
    "wlan_rsna_eapol.keydes.data_len",
    "eapol.keydes.key_len", "eapol.keydes.replay_counter",
    "eapol.len", "eapol.type",
]

# Features to REMOVE (leakage + identifiers + covariate shift)
REMOVE_FEATURES = [
    # MAC addresses / identifiers
    "wlan.bssid", "wlan.da", "wlan.ra", "wlan.sa", "wlan.ta",
    "wlan.ssid",
    # Crypto keys
    "wlan.rsn.ie.pmkid", "wlan.rsn.ie.gtk.key", "wlan.rsn.ie.igtk.key",
    "wlan_rsna_eapol.keydes.nonce", "wlan_rsna_eapol.keydes.data",
    "wlan_rsna_eapol.keydes.key_info.key_mic",
    "wlan.analysis.kck", "wlan.analysis.kek",
    # Time-epoch (covariate shift risk)
    "frame.time_epoch", "radiotap.mactime",
    # Vendor-specific / hardware-dependent
    "radiotap.vendor_oui",
    # Country info (environment-specific)
    "wlan.country_info.fnm", "wlan.country_info.code",
]

# ============================================================
# 2. CLASS MERGING MAP
# ============================================================
CLASS_MERGE = {
    "Normal": "Normal",
    "Deauth": "Flooding",
    "Disas": "Flooding",
    "(Re)Assoc": "State",
    "RogueAP": "Impersonation",
    "Evil_Twin": "Impersonation",
}

# Attack folder → expected label names
ATTACK_LABELS = {
    "Deauth": "Deauth",
    "Disas": "Disas",
    "ReAssoc": "(Re)Assoc",
    "Rogue_AP": "RogueAP",
    "Evil_Twin": "Evil_Twin",
}

# ============================================================
# 3. LOAD & MERGE ALL FILES
# ============================================================
print("=" * 60)
print("REALISE Agent 2: Preprocessing Engineer")
print("=" * 60)

log_lines = []
start_time = time.time()

def log(msg):
    print(msg)
    log_lines.append(msg)

log(f"Start: {pd.Timestamp.now()}")
log(f"Random seed: {RANDOM_SEED}")
log(f"Test size: {TEST_SIZE}, CV folds: {N_FOLDS}")

# Collect all CSV files
all_files = []
for attack_folder, label_name in ATTACK_LABELS.items():
    folder_path = os.path.join(RAW_DIR, attack_folder)
    csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    for f in csv_files:
        all_files.append((f, attack_folder, label_name))
    log(f"  {attack_folder}: {len(csv_files)} files")

log(f"\nTotal files to process: {len(all_files)}")

# Process files in batches
all_dfs = []
total_rows = 0
batch_size = 10

for i in range(0, len(all_files), batch_size):
    batch = all_files[i:i+batch_size]
    batch_dfs = []
    
    for filepath, attack_folder, label_name in batch:
        try:
            df = pd.read_csv(filepath, sep=',', encoding='ISO-8859-1',
                           low_memory=False, on_bad_lines='skip')
            
            # Keep only MAC/PHY features + Label
            keep_cols = [c for c in MAC_PHY_FEATURES if c in df.columns]
            if 'Label' in df.columns:
                keep_cols.append('Label')
            df = df[keep_cols]
            
            # Remove leakage features
            remove_cols = [c for c in REMOVE_FEATURES if c in df.columns]
            df = df.drop(columns=remove_cols, errors='ignore')
            
            # Merge class labels
            if 'Label' in df.columns:
                df['Label'] = df['Label'].map(CLASS_MERGE).fillna('Normal')
            
            batch_dfs.append(df)
            total_rows += len(df)
            
        except Exception as e:
            log(f"  ERROR: {os.path.basename(filepath)} - {e}")
    
    if batch_dfs:
        all_dfs.extend(batch_dfs)
    
    if (i // batch_size) % 5 == 0:
        elapsed = time.time() - start_time
        log(f"  Progress: {min(i+batch_size, len(all_files))}/{len(all_files)} files, {total_rows:,} rows ({elapsed:.0f}s)")

log(f"\nLoaded: {len(all_dfs)} dataframes, {total_rows:,} total rows")

# Merge all into one DataFrame
log("Merging all dataframes...")
df_all = pd.concat(all_dfs, ignore_index=True)
del all_dfs  # Free memory

log(f"Merged shape: {df_all.shape}")

# ============================================================
# 4. CLASS DISTRIBUTION
# ============================================================
log("\n--- Class Distribution ---")
class_counts = df_all['Label'].value_counts()
for label, count in class_counts.items():
    pct = count / len(df_all) * 100
    log(f"  {label}: {count:,} ({pct:.1f}%)")

# ============================================================
# 5. CLEANING
# ============================================================
log("\n--- Cleaning ---")

# Replace '?' with NaN (already done by pandas for numeric, but check)
df_all = df_all.replace('?', np.nan)

# Drop constant features (only 1 unique value)
feature_cols = [c for c in df_all.columns if c != 'Label']
nunique = df_all[feature_cols].nunique()
constant_cols = nunique[nunique <= 1].index.tolist()
if constant_cols:
    log(f"  Dropping {len(constant_cols)} constant features: {constant_cols}")
    df_all = df_all.drop(columns=constant_cols)

# Drop near-constant features (<= 5 unique values) — too little variance
near_const = nunique[(nunique > 1) & (nunique <= 5)].index.tolist()
if near_const:
    log(f"  Dropping {len(near_const)} near-constant features (≤5 unique)")
    df_all = df_all.drop(columns=near_const)

# Drop features with >90% missing
feature_cols = [c for c in df_all.columns if c != 'Label']
missing_pct = df_all[feature_cols].isnull().mean()
high_missing = missing_pct[missing_pct > 0.9].index.tolist()
if high_missing:
    log(f"  Dropping {len(high_missing)} features with >90% missing")
    df_all = df_all.drop(columns=high_missing)

# Refresh feature_cols after drops
feature_cols = [c for c in df_all.columns if c != 'Label']

# Drop rows with >50% missing values
row_missing_pct = df_all[feature_cols].isnull().mean(axis=1)
bad_rows = (row_missing_pct > 0.5).sum()
if bad_rows > 0:
    log(f"  Dropping {bad_rows:,} rows with >50% missing values")
    df_all = df_all[row_missing_pct <= 0.5]

# Impute remaining missing values
feature_cols = [c for c in df_all.columns if c != 'Label']
remaining_missing = df_all[feature_cols].isnull().sum().sum()
if remaining_missing > 0:
    log(f"  Imputing {remaining_missing:,} remaining missing values (median)")
    for col in feature_cols:
        if df_all[col].isnull().any():
            df_all[col] = df_all[col].fillna(df_all[col].median())

log(f"  After cleaning: {df_all.shape}")

# ============================================================
# 6. ENCODING
# ============================================================
log("\n--- Encoding ---")

# Encode Label column
le = LabelEncoder()
df_all['Label_encoded'] = le.fit_transform(df_all['Label'])
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
log(f"  Label encoding: {label_mapping}")

# Check if any feature columns are non-numeric
feature_cols = [c for c in df_all.columns if c not in ('Label', 'Label_encoded')]
non_numeric = []
for col in feature_cols:
    if df_all[col].dtype == 'object':
        non_numeric.append(col)

if non_numeric:
    log(f"  Encoding {len(non_numeric)} categorical features")
    for col in non_numeric:
        df_all[col] = pd.to_numeric(df_all[col], errors='coerce')
        df_all[col] = df_all[col].fillna(0)

# ============================================================
# 7. SAVE PROCESSED DATASET
# ============================================================
log("\n--- Saving Processed Dataset ---")
processed_path = os.path.join(PROCESSED_DIR, "awid3_4class.parquet")
df_all.to_parquet(processed_path, index=False)
file_size_mb = os.path.getsize(processed_path) / (1024**2)
log(f"  Saved: {processed_path} ({file_size_mb:.1f} MB)")
log(f"  Final shape: {df_all.shape}")
log(f"  Final features: {len(feature_cols)}")

# ============================================================
# 8. TRAIN/TEST SPLIT
# ============================================================
log("\n--- Train/Test Split ---")

X = df_all[feature_cols].values
y = df_all['Label_encoded'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

log(f"  Train: {X_train.shape[0]:,} samples")
log(f"  Test:  {X_test.shape[0]:,} samples")

# Check class distribution in splits
for split_name, y_split in [("Train", y_train), ("Test", y_test)]:
    unique, counts = np.unique(y_split, return_counts=True)
    dist = {le.inverse_transform([u])[0]: c for u, c in zip(unique, counts)}
    log(f"  {split_name} class dist: {dist}")

# Standardize (fit on train only!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save splits
train_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
train_df['Label_encoded'] = y_train
train_df['Label'] = le.inverse_transform(y_train)
train_df.to_parquet(os.path.join(SPLITS_DIR, "train.parquet"), index=False)

test_df = pd.DataFrame(X_test_scaled, columns=feature_cols)
test_df['Label_encoded'] = y_test
test_df['Label'] = le.inverse_transform(y_test)
test_df.to_parquet(os.path.join(SPLITS_DIR, "test.parquet"), index=False)

log(f"  Train saved: {os.path.join(SPLITS_DIR, 'train.parquet')}")
log(f"  Test saved:  {os.path.join(SPLITS_DIR, 'test.parquet')}")

# ============================================================
# 9. K-FOLD CV SPLITS
# ============================================================
log("\n--- K-Fold CV Splits ---")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_scaled, y_train)):
    X_fold_train = X_train_scaled[train_idx]
    y_fold_train = y_train[train_idx]
    X_fold_val = X_train_scaled[val_idx]
    y_fold_val = y_train[val_idx]
    
    fold_train_df = pd.DataFrame(X_fold_train, columns=feature_cols)
    fold_train_df['Label_encoded'] = y_fold_train
    fold_train_df['Label'] = le.inverse_transform(y_fold_train)
    fold_train_df.to_parquet(os.path.join(SPLITS_DIR, f"fold_{fold_idx}_train.parquet"), index=False)
    
    fold_val_df = pd.DataFrame(X_fold_val, columns=feature_cols)
    fold_val_df['Label_encoded'] = y_fold_val
    fold_val_df['Label'] = le.inverse_transform(y_fold_val)
    fold_val_df.to_parquet(os.path.join(SPLITS_DIR, f"fold_{fold_idx}_val.parquet"), index=False)
    
    unique, counts = np.unique(y_fold_val, return_counts=True)
    dist = {le.inverse_transform([u])[0]: c for u, c in zip(unique, counts)}
    log(f"  Fold {fold_idx}: train={len(train_idx):,}, val={len(val_idx):,}, val dist={dist}")

# ============================================================
# 10. SAVE METADATA
# ============================================================
log("\n--- Saving Metadata ---")

metadata = {
    "dataset": "AWID3 (5 management-frame attacks → 4-class merge)",
    "classes": label_mapping,
    "class_merge": CLASS_MERGE,
    "total_samples": int(len(df_all)),
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "n_features_original": 254,
    "n_features_final": len(feature_cols),
    "features_kept": feature_cols,
    "features_removed_leakage": REMOVE_FEATURES,
    "features_removed_constant": constant_cols,
    "features_removed_near_constant": near_const,
    "features_removed_high_missing": high_missing,
    "random_seed": RANDOM_SEED,
    "test_size": TEST_SIZE,
    "n_folds": N_FOLDS,
    "scaler": "StandardScaler (fit on train only)",
    "label_encoder_classes": le.classes_.tolist(),
    "timestamp": str(pd.Timestamp.now()),
}

with open(os.path.join(SPLITS_DIR, "metadata.json"), 'w') as f:
    json.dump(metadata, f, indent=2, default=str)

log(f"  Metadata saved: {os.path.join(SPLITS_DIR, 'metadata.json')}")

# ============================================================
# 11. PREPROCESSING LOG
# ============================================================
elapsed = time.time() - start_time
log(f"\n{'='*60}")
log(f"PREPROCESSING COMPLETE")
log(f"Time: {elapsed/60:.1f} minutes")
log(f"Final features: {len(feature_cols)}")
log(f"Final samples: {len(df_all):,}")
log(f"{'='*60}")

with open(os.path.join(REPORT_DIR, "preprocessing_log.md"), 'w') as f:
    f.write("# REALISE Preprocessing Log\n\n")
    f.write(f"**Date:** {pd.Timestamp.now()}\n")
    f.write(f"**Time:** {elapsed/60:.1f} minutes\n\n")
    f.write("```\n")
    for line in log_lines:
        f.write(line + "\n")
    f.write("```\n")
    f.write(f"\n## Final Dataset Summary\n\n")
    f.write(f"- **Samples:** {len(df_all):,}\n")
    f.write(f"- **Features:** {len(feature_cols)}\n")
    f.write(f"- **Classes:** {label_mapping}\n")
    f.write(f"- **Train:** {len(X_train):,} | **Test:** {len(X_test):,}\n")
    f.write(f"- **CV Folds:** {N_FOLDS}\n")

print(f"\nLog saved: {os.path.join(REPORT_DIR, 'preprocessing_log.md')}")
