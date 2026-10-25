"""Stage 2 (run 7 Jul 2026): drop positional fields, 80/20 split, scaling, 5 folds -> data/processed/ (15 features)."""
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

# ===== LOAD =====
print("[1] Loading existing parquet...")
pdf = pq.read_table(str(ROOT / 'data' / 'stage1' / 'awid3_4class.parquet')).to_pandas()
print(f"    Loaded: {pdf.shape}")

# Separate labels from features
label_col = 'Label'
y_raw = pdf[label_col]
# Drop BOTH label columns
X = pdf.drop(columns=[label_col, 'Label_encoded'])
print(f"    X: {X.shape} (features only), y: {y_raw.shape}")
print(f"    Class distribution:\n{y_raw.value_counts().to_string()}")

# ===== DROP POSITIONAL LEAKAGE =====
print("\n[2] Dropping positional leakage...")
for col in ['frame.number', 'frame.time_relative']:
    X = X.drop(columns=[col])
    print(f"    Dropped: {col}")

# VERIFY exactly 15
assert X.shape[1] == 15, f"Expected 15 features, got {X.shape[1]}: {X.columns.tolist()}"
print(f"    ✅ Verified: {X.shape[1]} features")
print(f"    Features: {X.columns.tolist()}")

# ===== LABEL ENCODE =====
print("\n[3] Label encoding...")
le = LabelEncoder()
y = le.fit_transform(y_raw)
print(f"    Classes: {le.classes_.tolist()} → {list(range(len(le.classes_)))}")

# ===== 80/20 SPLIT =====
print("\n[4] Stratified 80/20 split...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"    Train: {X_train.shape[0]:,}, Test: {X_test.shape[0]:,}")

# ===== SCALE =====
print("\n[5] StandardScaling (fit on train only)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===== 5-FOLD CV =====
print("\n[6] Building 5-fold StratifiedKFold...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_indices = {}
for i, (train_idx, val_idx) in enumerate(skf.split(X_train_scaled, y_train)):
    fold_indices[f'fold_{i}'] = {'train': train_idx.tolist(), 'val': val_idx.tolist()}

# ===== SAVE =====
out = str(ROOT / 'data'); os.makedirs(f'{out}/processed', exist_ok=True)
col_names = X.columns.tolist()

# Train parquet
pdf_train = pd.DataFrame(X_train_scaled, columns=col_names)
pdf_train['label'] = y_train
pdf_train.to_parquet(f'{out}/processed/awid3_mgmt_15feat.parquet', index=False)

# Test parquet  
pdf_test = pd.DataFrame(X_test_scaled, columns=col_names)
pdf_test['label'] = y_test
pdf_test.to_parquet(f'{out}/processed/awid3_mgmt_15feat_test.parquet', index=False)

# Folds
with open(f'{out}/processed/folds.json', 'w') as f:
    json.dump(fold_indices, f)

# Scaler, encoder, feature names
import joblib
joblib.dump(scaler, f'{out}/processed/scaler.joblib')
joblib.dump(le, f'{out}/processed/label_encoder.joblib')
with open(f'{out}/processed/feature_names.json', 'w') as f:
    json.dump(col_names, f)

# Versions
import sklearn, shap, scipy
with open(f'{out}/processed/versions.txt', 'w') as f:
    f.write(f"python={os.sys.version.split()[0]}\n"
            f"scikit-learn={sklearn.__version__}\n"
            f"shap={shap.__version__}\n"
            f"pandas={pd.__version__}\n"
            f"numpy={np.__version__}\n"
            f"scipy={scipy.__version__}\n"
            f"pyarrow={pq.__version__}\n")

# ===== REPORT =====
import joblib
report = f"""# Preprocessing Report — REALISE v2
**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}

## Pipeline
1. Loaded from v1 preprocessed parquet (MAC/IP leakage already removed)
2. Dropped positional leakage: frame.number, frame.time_relative → 17→15 features
3. Label encoding: {le.classes_.tolist()}
4. Stratified 80/20 split (seed=42)
5. StandardScaler (fit train only)
6. 5-fold StratifiedKFold (seed=42)

## Features (15)
{chr(10).join(f'- {c}' for c in col_names)}

## Class Distribution
| Class | Count | % |
|-------|-------|---|
{chr(10).join(f'| {le.classes_[i]} | {np.bincount(y)[i]:,} | {100*np.bincount(y)[i]/len(y):.2f}% |' for i in range(len(le.classes_)))}

## Split
- Train: {X_train.shape[0]:,} rows
- Test:  {X_test.shape[0]:,} rows
- Ratio: {X_train.shape[0]/pdf.shape[0]:.1%} / {X_test.shape[0]/pdf.shape[0]:.1%}

## Versions
{open(f'{out}/processed/versions.txt').read()}
"""

with open(str(ROOT / 'logs' / 'preprocessing_report.md'), 'w') as f:
    f.write(report)

print(f"\n{'='*50}")
print(f"✅ T1 COMPLETE — Preprocessing Pipeline")
print(f"   Features: {X.shape[1]}")
print(f"   Train: {X_train.shape[0]:,} rows")
print(f"   Test:  {X_test.shape[0]:,} rows")
print(f"   Folds: 5 (indices saved)")
print(f"   Files: awid3_mgmt_15feat.parquet + test + folds.json")

