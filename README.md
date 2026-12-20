# REALISE — reproducibility package

Code, configuration and result files for:

1. **N. Baharudin, F. H. Mohd Ali.** *REALISE: Explainability-Guided Feature Selection Under Leakage-Audited Chronological Evaluation for IEEE 802.11 Management-Frame Intrusion Detection.* (submitted to Pertanika Journal of Science & Technology)
2. **N. Baharudin, F. H. Mohd Ali.** *Client-Side IEEE 802.11 Intrusion Detection Without Monitor Mode: An Observability-Constrained Evaluation on AWID3.* (in preparation)

The AWID3 dataset itself is **not** redistributed here. See [Data](#data).

---

## Data

- **AWID3**: E. Chatzoglou, G. Kambourakis, C. Kolias, "Empirical evaluation of attacks against IEEE 802.11 enterprise networks: The AWID3 dataset," *IEEE Access* 9, 2021. Official site: <https://icsdweb.aegean.gr/awid/> (registration required).
- The CSV release was read from a public mirror for convenience; users should obtain AWID3 from the official site under its registration terms. Five management-frame recordings are used: `1.Deauth` (33 files), `2.Disas` (41), `3.(Re)Assoc` (37), `4.Rogue_AP` (40), `12.Evil_Twin` (76). That is 227 CSV files, 14.6 GB, and 11,235,995 labelled frames.
- Labels are grouped into 4 classes: Normal; Flooding = Deauth + Disas; State = (Re)Assoc; Impersonation = RogueAP + Evil_Twin.

## Environment

Python 3.11, then:
```bash
python3.11 -m venv venv && venv/bin/pip install -r requirements.txt
```
The pinned versions in `requirements.txt` are the ones used for all reported results. Memory: the chronological experiments load 11.2 M rows and peak at ~4 GB. Run the experiment scripts one at a time.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 0a | `data_fetch/fetch_e9_raw.py` | `data/e9_raw/<recording>/NNN.parquet`: capture order preserved, used by every chronological experiment |
| 0b | `data_fetch/fetch_e11_addr.py` | `data/e11_addr/…`: receiver/transmitter/BSSID addresses + beacon timestamp (Paper 2 frame views only; never model inputs) |
| 1 | `preprocessing/01_preprocess_raw.py` | `data/stage1/awid3_4class.parquet` |
| 2 | `preprocessing/02_build_processed_15.py` | `data/processed/` (15 features, stratified 80/20 split, 5 folds) |
| 3 | `preprocessing/03_drop_tsf_11.py` | `data/processed_11/` (**11 features**, the feature set used in both papers) |
| 4 | `REALISE_FEATSET=11 python experiments/run_experiments.py` | E1–E8 → `experiments/feat11/e*/results.json` |
| 5 | `REALISE_FEATSET=11 python experiments/e10/run_e10.py` | E10 random-constant control |
| 6 | `REALISE_FEATSET=11 python experiments/e5/run_repcv.py` | 10×5 repeated CV + statistical tests |
| 7 | `REALISE_FEATSET=11 python experiments/e9/run_e9prime.py` | E9′: 2×2 leakage control + time-block selection (chronological) |
| 8 | `python experiments/e11/run_e11.py` | Paper 2: feature-profile ceilings, survival, constrained selection |
| 9 | `python experiments/e11/run_e11_robust.py` | Paper 2: split-point / seed / CV robustness, add-one radio field |
| 10 | `python experiments/e11/run_e11_frames.py` | Paper 2: victim-client frame views V1/V2 |
| 11 | `python experiments/multiclf/run_multiclf.py` | RandomForest + LightGBM re-evaluation of the key results |
| 12 | `figures/v3/gen_fig2_cm.py`, `figures/paper2/gen_fig_coverage.py`, `pdflatex figures/v3/figure1_pipeline.tex` | Figures |

`run_all.sh` runs steps 3–12 in order (steps 0–2 must be done once beforehand).

## Mapping to the papers

**Paper 1 (REALISE)**
- Table: held-out detection by method and *k* → `results/feat11/e2`, `e4`
- Table: consensus REALISE scores → `results/feat11/e4/results.json`
- Tables: repeated-CV stability + tests → `results/feat11/e5/results_repcv.json`
- Table: practicality → `results/feat11/e6`
- Tables: weight sensitivity, ablation → `results/feat11/e7`, `e8`
- Tables: random vs chronological (2×2), time-block selection → `results/e9/results_e9prime_feat11.json`; TSF diagnostic → `results/e9/results_e9prime_tsf_diag.json`; 15-feature history → `results/e9/results_e9prime.json`
- E10 random-constant control → `results/feat11/e10`
- Classifier robustness (RF, LightGBM) → `results/feat11/multiclf/results_multiclf.json`

**Paper 2 (observability)**
- Feature profiles, survival, constrained selection → `results/feat11/e11/results_e11.json`
- Robustness table → `results/feat11/e11/results_e11_robust.json`
- Frame views, coverage figure → `results/feat11/e11/results_e11_frames.json`
- nl80211 basis for the profiles → `include/uapi/linux/nl80211.h` (Linux master, accessed 25 Oct 2026); the attributes used are listed in `results_e11.json` → `sources`.

`results/legacy_15feat/` holds the superseded 15-feature results (with TSF fields). They are kept only for traceability.

## Known properties of the preprocessing (stated for transparency)

- Step 1 drops constant **and near-constant (≤ 5 unique values)** features, features with > 90 % missing values, and rows with > 50 % missing values.
- In step 1, remaining missing values are median-imputed **on the full dataset before the train/test split**. All chronological experiments (E9′, Paper 2) instead re-ingest the raw CSVs and fit imputation and scaling on the training side only.
- Labels not in the class map are mapped to Normal in step 1. The chronological loader drops 31 malformed rows that have no label.
- The step-1 run (20 Jun 2026) read locally renamed recording folders; see the note at the top of `01_preprocess_raw.py`.

## Determinism

Seed 42 is used throughout (`train_test_split`, `StratifiedKFold`, classifiers, SHAP sampling). DecisionTree results are deterministic up to tie-breaking (≤ 0.009 Macro-F1 across seeds; see `results_e11_robust.json`).

## Licence

Code: MIT (see `LICENSE`). AWID3 is subject to its own terms of use.
