#!/usr/bin/env python3
"""
REALISE v2 — Master Experiment Runner
Runs T2–T7 + T11 in sequence with SHAP caching.
Usage: venv/bin/python experiments/run_experiments.py [--skip-shap]
"""
import sys, os, json, time, warnings, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, kendalltau
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, confusion_matrix,
    classification_report
)
from sklearn.preprocessing import LabelEncoder
import joblib
import shap

warnings.filterwarnings('ignore')

# ─── Config ───────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'processed'
SHAP_DIR = ROOT / 'shap_cache'
RESULTS = ROOT / 'experiments'
LOG_DIR = ROOT / 'logs'

RANDOM_STATE = 42
N_FOLDS = 5
# FEATSET=15 (V2 original) or 11 (TSF clock features removed after E9' diagnostic, 25 Oct 2026)
FEATSET = os.environ.get('REALISE_FEATSET', '15')
if FEATSET == '11':
    DATA = ROOT / 'data' / 'processed_11'
    SHAP_DIR = ROOT / 'shap_cache_11'
    RESULTS = ROOT / 'experiments' / 'feat11'
    K_VALUES = [3, 5, 7, 11]
    PRIMARY_K = 7
else:
    K_VALUES = [5, 10, 15]
    PRIMARY_K = 10
PARQ_TRAIN, PARQ_TEST = 'awid3_mgmt_15feat.parquet', 'awid3_mgmt_15feat_test.parquet'
SHAP_SAMPLE = 50_000
BATCH_SIZE = 100_000

# Domain & Cost scores (Table II)
DOMAIN = {
    'wlan.fc.subtype': 1.00, 'frame.time_delta': 0.90,
    'frame.time_delta_displayed': 0.85, 'wlan.duration': 0.85,
    'wlan_radio.phy': 0.80, 'frame.len': 0.75,
    'radiotap.datarate': 0.70, 'radiotap.dbm_antsignal': 0.65,
    'wlan_radio.signal_dbm': 0.65, 'wlan_radio.duration': 0.60,
    'wlan_radio.data_rate': 0.55, 'radiotap.timestamp.ts': 0.30,
    'wlan_radio.timestamp': 0.30, 'wlan_radio.end_tsf': 0.25,
    'wlan_radio.start_tsf': 0.25,
}
COST = {
    'wlan.fc.subtype': 0.05, 'frame.time_delta': 0.10,
    'frame.time_delta_displayed': 0.10, 'wlan.duration': 0.10,
    'wlan_radio.phy': 0.40, 'frame.len': 0.05,
    'radiotap.datarate': 0.40, 'radiotap.dbm_antsignal': 0.40,
    'wlan_radio.signal_dbm': 0.40, 'wlan_radio.duration': 0.50,
    'wlan_radio.data_rate': 0.40, 'radiotap.timestamp.ts': 0.70,
    'wlan_radio.timestamp': 0.70, 'wlan_radio.end_tsf': 0.80,
    'wlan_radio.start_tsf': 0.80,
}
COST_CATEGORY = {
    'wlan.fc.subtype': 'Low', 'frame.time_delta': 'Low',
    'frame.time_delta_displayed': 'Low', 'wlan.duration': 'Low',
    'frame.len': 'Low',
    'wlan_radio.phy': 'Medium', 'radiotap.datarate': 'Medium',
    'radiotap.dbm_antsignal': 'Medium', 'wlan_radio.signal_dbm': 'Medium',
    'wlan_radio.duration': 'Medium', 'wlan_radio.data_rate': 'Medium',
    'radiotap.timestamp.ts': 'High', 'wlan_radio.timestamp': 'High',
    'wlan_radio.end_tsf': 'High', 'wlan_radio.start_tsf': 'High',
}

for d in [SHAP_DIR, LOG_DIR] + [RESULTS / f'e{i}' for i in range(1, 11)]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Data Loading ─────────────────────────────────────────────
def load_data():
    train = pd.read_parquet(DATA / PARQ_TRAIN)
    test = pd.read_parquet(DATA / PARQ_TEST)
    X_train = train.drop(columns=['label']).values
    y_train = train['label'].values
    X_test = test.drop(columns=['label']).values
    y_test = test['label'].values
    feature_names = train.drop(columns=['label']).columns.tolist()

    with open(DATA / 'folds.json') as f:
        folds_data = json.load(f)

    folds = []
    for i in range(N_FOLDS):
        fold = folds_data[f'fold_{i}']
        folds.append((np.array(fold['train']), np.array(fold['val'])))

    class_names = ['Flooding', 'Impersonation', 'Normal', 'State']
    return X_train, y_train, X_test, y_test, feature_names, folds, class_names


def make_classifier():
    return DecisionTreeClassifier(
        max_depth=15, class_weight='balanced', random_state=RANDOM_STATE
    )


def evaluate(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    per_class = {}
    for i, name in enumerate(class_names):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        fn = cm[i].sum() - cm[i, i]
        tp = cm[i, i]
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        per_class[name] = {
            'recall': recall_score(y_true, y_pred, labels=[i], average=None)[0],
            'f1': f1_score(y_true, y_pred, labels=[i], average=None)[0],
            'fpr': float(fpr),
        }

    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
        'per_class': per_class,
        'cm': cm.tolist(),
        'cm_norm': cm_norm.tolist(),
    }


def compute_shap_cached(clf, X_sample, feature_names, fold_idx=None):
    """Compute SHAP values, caching to disk."""
    cache_key = hashlib.md5(
        f"{fold_idx}_{X_sample.shape}_{RANDOM_STATE}".encode()
    ).hexdigest()[:12]
    cache_file = SHAP_DIR / f'shap_fold{fold_idx}_{cache_key}.npy'

    if cache_file.exists():
        shap_vals = np.load(cache_file)
    else:
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = np.array(shap_vals)
        np.save(cache_file, shap_vals)

    return shap_vals


def compute_feature_importance(clf, X, y, feature_names, method='shap'):
    """Compute feature importance by various methods."""
    if method == 'shap':
        idx = np.random.RandomState(RANDOM_STATE).choice(
            len(X), min(SHAP_SAMPLE, len(X)), replace=False
        )
        shap_vals = compute_shap_cached(clf, X[idx], feature_names, fold_idx=None)
        if shap_vals.ndim == 3:
            importance = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            importance = np.abs(shap_vals).mean(axis=0)
        return importance / (importance.max() or 1)

    elif method == 'mi':
        # MI on full dataset is O(n²) with k-NN — use sample
        idx = np.random.RandomState(RANDOM_STATE).choice(
            len(X), min(100_000, len(X)), replace=False
        )
        mi = mutual_info_classif(X[idx], y[idx], random_state=RANDOM_STATE)
        return mi / (mi.max() or 1)

    elif method == 'rf':
        # RF on sample for speed
        idx = np.random.RandomState(RANDOM_STATE).choice(
            len(X), min(100_000, len(X)), replace=False
        )
        rf = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)
        rf.fit(X[idx], y[idx])
        return rf.feature_importances_ / (rf.feature_importances_.max() or 1)

    elif method == 'rfe':
        from sklearn.svm import SVC
        estimator = SVC(kernel='linear', random_state=RANDOM_STATE)
        # For 11M rows, use a sample
        idx = np.random.RandomState(RANDOM_STATE).choice(
            len(X), min(50_000, len(X)), replace=False
        )
        rfe = RFE(estimator, n_features_to_select=1, step=1)
        rfe.fit(X[idx], y[idx])
        scores = np.ones(len(feature_names))
        for i, rank in enumerate(rfe.ranking_):
            scores[i] = 1.0 / rank
        return scores / (scores.max() or 1)

    else:
        raise ValueError(f"Unknown method: {method}")


# ═══════════════════════════════════════════════════════════════
# T2: E1 — Full-feature baseline
# ═══════════════════════════════════════════════════════════════
def run_e1_baseline(X_train, y_train, X_test, y_test, feature_names, class_names):
    print("=" * 60)
    print("T2: E1 — Full-Feature Baseline (15 features)")
    print("=" * 60)

    t0 = time.time()
    clf = make_classifier()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    pred_time = time.time() - t0 - train_time

    metrics = evaluate(y_test, y_pred, class_names)

    import io, pickle
    buf = io.BytesIO()
    pickle.dump(clf, buf)
    model_size = buf.tell() / (1024 * 1024)

    results = {
        'experiment': 'E1',
        'n_features': len(feature_names),
        'train_time_s': round(train_time, 1),
        'pred_time_s': round(pred_time, 4),
        'model_size_mb': round(model_size, 4),
        **metrics,
    }

    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"  Train time: {train_time:.1f}s")
    print(f"  Model size: {model_size:.4f} MB")
    for cls, vals in metrics['per_class'].items():
        print(f"    {cls}: F1={vals['f1']:.4f}, Recall={vals['recall']:.4f}, FPR={vals['fpr']:.6f}")

    with open(RESULTS / 'e1' / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    joblib.dump(clf, RESULTS / 'e1' / 'model.joblib')
    return clf, results


# ═══════════════════════════════════════════════════════════════
# T3: E2/E3 — Static Feature Selection Baselines
# ═══════════════════════════════════════════════════════════════
def run_e2_e3_baselines(X_train, y_train, X_test, y_test,
                         feature_names, class_names):
    print("\n" + "=" * 60)
    print("T3: E2/E3 — Static FS Baselines (MI, RFE, RF, SHAP-only)")
    print("=" * 60)

    methods = {
        'MI': 'mi',
        'RFE': 'rfe',
        'RF': 'rf',
        'SHAP': 'shap',
    }

    all_results = {}

    for method_name, method_key in methods.items():
        print(f"\n  --- {method_name} ---")

        # Train full model for importance
        clf_full = make_classifier()
        clf_full.fit(X_train, y_train)

        # Compute importance
        importance = compute_feature_importance(
            clf_full, X_train, y_train, feature_names, method=method_key
        )

        # Rank features
        ranked_idx = np.argsort(importance)[::-1]

        for k in K_VALUES:
            top_idx = ranked_idx[:k]
            X_train_k = X_train[:, top_idx]
            X_test_k = X_test[:, top_idx]

            t0 = time.time()
            clf_k = make_classifier()
            clf_k.fit(X_train_k, y_train)
            train_t = time.time() - t0

            y_pred = clf_k.predict(X_test_k)
            metrics = evaluate(y_test, y_pred, class_names)
            import io, pickle as _pkl
            _buf = io.BytesIO()
            _pkl.dump(clf_k, _buf)
            model_mb = _buf.tell() / (1024 * 1024)

            # Latency (amortised)
            t1 = time.time()
            clf_k.predict(X_test_k[:BATCH_SIZE])
            batch_time = time.time() - t1
            amortised_us = (batch_time / min(BATCH_SIZE, len(X_test_k))) * 1e6

            # Single-frame latency
            single_times = []
            n_single = min(10_000, len(X_test_k))
            for i in range(n_single):
                t_s = time.time()
                clf_k.predict(X_test_k[i:i+1])
                single_times.append(time.time() - t_s)
            single_ms_mean = np.mean(single_times) * 1000
            single_ms_p95 = np.percentile(single_times, 95) * 1000

            reduction = (1 - k / len(feature_names)) * 100

            # Cost breakdown
            selected_names = [feature_names[i] for i in top_idx]
            cost_counts = {'Low': 0, 'Medium': 0, 'High': 0}
            for fn in selected_names:
                cost_counts[COST_CATEGORY[fn]] += 1

            key = f"{method_name}_k{k}"
            all_results[key] = {
                'method': method_name,
                'k': k,
                'features': selected_names,
                'accuracy': metrics['accuracy'],
                'macro_f1': metrics['macro_f1'],
                'reduction_pct': round(reduction, 1),
                'amortised_latency_us': round(amortised_us, 5),
                'single_latency_ms_mean': round(single_ms_mean, 5),
                'single_latency_ms_p95': round(single_ms_p95, 5),
                'model_size_mb': round(model_mb, 4),
                'train_time_s': round(train_t, 1),
                'cost_low': cost_counts['Low'],
                'cost_med': cost_counts['Medium'],
                'cost_high': cost_counts['High'],
                'per_class': metrics['per_class'],
            }
            print(f"    k={k}: Macro-F1={metrics['macro_f1']:.4f}, "
                  f"Reduction={reduction:.1f}%, Lat={amortised_us:.5f}µs")

    with open(RESULTS / 'e2' / 'results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    return all_results


# ═══════════════════════════════════════════════════════════════
# T4: E4 — REALISE Per-Fold Scoring + Consensus
# ═══════════════════════════════════════════════════════════════
def compute_psi(all_fold_ranks, m):
    """Cross-fold SHAP ranking consistency Ψ(f)."""
    k = len(all_fold_ranks)
    psi = np.zeros(m)
    for fi in range(m):
        sum_diff = 0.0
        pair_count = 0
        for i in range(k):
            for j in range(i + 1, k):
                sum_diff += abs(all_fold_ranks[i][fi] - all_fold_ranks[j][fi])
                pair_count += 1
        psi[fi] = 1.0 - (2.0 / (k * (k - 1))) * (sum_diff / (m - 1))
    return psi


def run_e4_realise(X_train, y_train, X_test, y_test,
                   feature_names, folds, class_names):
    print("\n" + "=" * 60)
    print("T4: E4 — REALISE Per-Fold Scoring + Consensus")
    print("=" * 60)

    alpha, beta, gamma, delta = 0.40, 0.30, 0.20, 0.10
    m = len(feature_names)
    k_folds = 5

    # Domain and cost vectors (fixed)
    D_vec = np.array([DOMAIN[fn] for fn in feature_names])
    C_vec = np.array([COST[fn] for fn in feature_names])

    all_fold_rankings = []
    all_fold_scores = []
    all_fold_shap_ranks = []

    for fold_i in range(N_FOLDS):
        train_idx, val_idx = folds[fold_i]
        X_fold_train = X_train[train_idx]
        y_fold_train = y_train[train_idx]

        # Train DT on this fold
        clf_fold = make_classifier()
        clf_fold.fit(X_fold_train, y_fold_train)

        # SHAP on sample
        idx = np.random.RandomState(RANDOM_STATE + fold_i).choice(
            len(X_fold_train), min(SHAP_SAMPLE, len(X_fold_train)), replace=False
        )
        shap_vals = compute_shap_cached(
            clf_fold, X_fold_train[idx], feature_names, fold_idx=fold_i
        )
        if shap_vals.ndim == 3:
            phi_fold = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            phi_fold = np.abs(shap_vals).mean(axis=0)
        phi_fold = phi_fold / (phi_fold.max() or 1)

        # Track SHAP ranks for Ψ
        shap_ranks = np.zeros(m, dtype=int)
        sorted_idx = np.argsort(phi_fold)[::-1]
        for rank, fi in enumerate(sorted_idx):
            shap_ranks[fi] = rank
        all_fold_shap_ranks.append(shap_ranks)

        all_fold_rankings.append({
            'fold': fold_i,
            'shap_importance': phi_fold.tolist(),
            'shap_ranks': shap_ranks.tolist(),
        })

    # Compute Ψ (needs all folds' SHAP rankings)
    psi_vec = compute_psi(all_fold_shap_ranks, m)
    print(f"  Ψ (consistency) range: [{psi_vec.min():.4f}, {psi_vec.max():.4f}]")

    # Now compute full REALISE score per fold
    for fold_i in range(N_FOLDS):
        phi_fold = np.array(all_fold_rankings[fold_i]['shap_importance'])
        S_fold = alpha * phi_fold + beta * psi_vec + gamma * D_vec - delta * C_vec

        ranked_idx = np.argsort(S_fold)[::-1]
        all_fold_scores.append(S_fold)
        all_fold_rankings[fold_i]['realise_score'] = S_fold.tolist()
        all_fold_rankings[fold_i]['realise_ranking'] = [
            feature_names[i] for i in ranked_idx
        ]

    # Consensus: mean score across folds
    consensus_scores = np.mean(all_fold_scores, axis=0)
    consensus_std = np.std(all_fold_scores, axis=0, ddof=1)
    consensus_ranked = np.argsort(consensus_scores)[::-1]

    print(f"\n  Consensus Top-10:")
    for r, fi in enumerate(consensus_ranked[:10]):
        fn = feature_names[fi]
        print(f"    {r+1}. {fn}: {consensus_scores[fi]:.4f} ± {consensus_std[fi]:.4f}")

    # Train on consensus top-10
    top10_idx = consensus_ranked[:PRIMARY_K]
    X_train_10 = X_train[:, top10_idx]
    X_test_10 = X_test[:, top10_idx]

    clf_r10 = make_classifier()
    clf_r10.fit(X_train_10, y_train)
    y_pred_r10 = clf_r10.predict(X_test_10)
    metrics_r10 = evaluate(y_test, y_pred_r10, class_names)

    # Cost breakdown for top-10
    selected_names = [feature_names[i] for i in top10_idx]
    cost_counts = {'Low': 0, 'Medium': 0, 'High': 0}
    for fn in selected_names:
        cost_counts[COST_CATEGORY[fn]] += 1

    # Latency
    t0 = time.time()
    clf_r10.predict(X_test_10[:BATCH_SIZE])
    batch_time = time.time() - t0
    amortised_us = (batch_time / min(BATCH_SIZE, len(X_test_10))) * 1e6

    results = {
        'experiment': 'E4',
        'weights': {'alpha': alpha, 'beta': beta, 'gamma': gamma, 'delta': delta},
        'consensus_ranking': [
            {
                'rank': r + 1,
                'feature': feature_names[fi],
                'score_mean': round(float(consensus_scores[fi]), 4),
                'score_std': round(float(consensus_std[fi]), 4),
                'shap_mean': round(float(np.mean([all_fold_rankings[f]['shap_importance'][fi] for f in range(N_FOLDS)])), 4),
                'psi': round(float(psi_vec[fi]), 4),
                'domain': round(float(D_vec[fi]), 2),
                'cost': round(float(C_vec[fi]), 2),
            }
            for r, fi in enumerate(consensus_ranked)
        ],
        'top10_features': selected_names,
        'top10_macro_f1': metrics_r10['macro_f1'],
        'top10_accuracy': metrics_r10['accuracy'],
        'top10_per_class': metrics_r10['per_class'],
        'top10_cm': metrics_r10['cm'],
        'top10_amortised_lat_us': round(amortised_us, 5),
        'cost_low': cost_counts['Low'],
        'cost_med': cost_counts['Medium'],
        'cost_high': cost_counts['High'],
        'per_fold_rankings': all_fold_rankings,
    }

    print(f"\n  Top-10 Macro-F1: {metrics_r10['macro_f1']:.4f}")
    print(f"  Top-10 Accuracy: {metrics_r10['accuracy']:.4f}")

    with open(RESULTS / 'e4' / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    joblib.dump(clf_r10, RESULTS / 'e4' / 'model_top10.joblib')
    return results


# ═══════════════════════════════════════════════════════════════
# T5: E5 — Stability Analysis + Wilcoxon
# ═══════════════════════════════════════════════════════════════
def run_e5_stability(e4_results, e2_results, feature_names, class_names):
    print("\n" + "=" * 60)
    print("T5: E5 — Stability Analysis + Wilcoxon Significance")
    print("=" * 60)

    per_fold = e4_results['per_fold_rankings']
    k_folds = 5

    # REALISE: per-fold rankings → top-k subsets
    def get_topk_subsets(rankings, k):
        return [set(r[:k]) for r in rankings]

    def jaccard_pairs(subsets):
        pairs = []
        for i in range(len(subsets)):
            for j in range(i + 1, len(subsets)):
                inter = len(subsets[i] & subsets[j])
                union = len(subsets[i] | subsets[j])
                pairs.append(inter / union if union > 0 else 1.0)
        return pairs

    def rank_corr_pairs(rankings):
        """Convert feature rankings to rank vectors and compute Spearman/Kendall."""
        # rankings is list of list of feature names (ordered)
        all_features = rankings[0]
        m = len(all_features)
        feat_to_idx = {f: i for i, f in enumerate(all_features)}

        spear_pairs = []
        kend_pairs = []
        for i in range(len(rankings)):
            for j in range(i + 1, len(rankings)):
                r_i = np.array([rankings[i].index(f) if f in rankings[i] else m
                                for f in all_features])
                r_j = np.array([rankings[j].index(f) if f in rankings[j] else m
                                for f in all_features])
                sp, _ = spearmanr(r_i, r_j)
                kt, _ = kendalltau(r_i, r_j)
                spear_pairs.append(sp)
                kend_pairs.append(kt)
        return spear_pairs, kend_pairs

    # REALISE stability
    realise_rankings = [p['realise_ranking'] for p in per_fold]
    realise_jac = {}
    realise_spear = {}
    realise_kend = {}

    for k in K_VALUES:
        subsets = get_topk_subsets(realise_rankings, k)
        jac_pairs = jaccard_pairs(subsets)
        realise_jac[k] = {'mean': float(np.mean(jac_pairs)), 'std': float(np.std(jac_pairs, ddof=1)),
                          'pairs': jac_pairs}

    # SHAP-only stability (from E2 baseline SHAP rankings)
    # We need per-fold SHAP rankings for SHAP-only. Recompute from saved per-fold data.
    shap_rankings = []
    for p in per_fold:
        shap_imp = np.array(p['shap_importance'])
        ranked = np.argsort(shap_imp)[::-1]
        shap_rankings.append([feature_names[i] for i in ranked])

    shap_jac = {}
    for k in K_VALUES:
        subsets = get_topk_subsets(shap_rankings, k)
        jac_pairs = jaccard_pairs(subsets)
        shap_jac[k] = {'mean': float(np.mean(jac_pairs)), 'std': float(np.std(jac_pairs, ddof=1)),
                       'pairs': jac_pairs}

    # RFE stability
    # For RFE: deterministic given the same data, so per-fold RFE rankings
    rfe_rankings = []
    for fold_i in range(k_folds):
        train_idx, val_idx = folds[fold_i]
        X_ft = X_train[train_idx]
        y_ft = y_train[train_idx]
        importance = compute_feature_importance(
            make_classifier(), X_ft, y_ft, feature_names, method='rfe'
        )
        ranked = np.argsort(importance)[::-1]
        rfe_rankings.append([feature_names[i] for i in ranked])

    rfe_jac = {}
    for k in K_VALUES:
        subsets = get_topk_subsets(rfe_rankings, k)
        jac_pairs = jaccard_pairs(subsets)
        rfe_jac[k] = {'mean': float(np.mean(jac_pairs)), 'std': float(np.std(jac_pairs, ddof=1)),
                      'pairs': jac_pairs}

    # Rank correlations at k=10
    realise_spear_pairs, realise_kend_pairs = rank_corr_pairs(
        [r[:PRIMARY_K] for r in realise_rankings]
    )
    shap_spear_pairs, shap_kend_pairs = rank_corr_pairs(
        [r[:PRIMARY_K] for r in shap_rankings]
    )
    rfe_spear_pairs, rfe_kend_pairs = rank_corr_pairs(
        [r[:PRIMARY_K] for r in rfe_rankings]
    )

    # Wilcoxon tests
    def wilcoxon_test(realise_vals, baseline_vals, metric_name):
        if len(realise_vals) != len(baseline_vals):
            return {'significant': False, 'p': None, 'effect_size': None, 'note': 'length mismatch'}

        diff = np.array(realise_vals) - np.array(baseline_vals)
        if np.all(diff == 0):
            return {'significant': False, 'p': 1.0, 'effect_size': 0.0}

        stat, p = wilcoxon(realise_vals, baseline_vals, zero_method='wilcox')
        # Rank-biserial correlation
        n = len(diff)
        pos = np.sum(diff > 0)
        effect = (pos - (n - pos)) / n if n > 0 else 0

        return {
            'significant': bool(p < 0.05),
            'p': float(p),
            'effect_size': float(effect),
            'statistic': float(stat),
        }

    tests = {}
    tests['jaccard_k10'] = wilcoxon_test(
        realise_jac[PRIMARY_K]['pairs'], shap_jac[PRIMARY_K]['pairs'], 'Jaccard@10'
    )
    tests['jaccard_kmax'] = wilcoxon_test(
        realise_jac[K_VALUES[-1]]['pairs'], shap_jac[K_VALUES[-1]]['pairs'], 'Jaccard@all'
    )
    tests['spearman'] = wilcoxon_test(
        realise_spear_pairs, shap_spear_pairs, 'Spearman'
    )
    tests['kendall'] = wilcoxon_test(
        realise_kend_pairs, shap_kend_pairs, 'Kendall'
    )

    # Holm correction
    p_values = [tests[t]['p'] for t in ['jaccard_k10', 'spearman', 'kendall']
                if tests[t]['p'] is not None]
    if p_values:
        sorted_p = sorted(p_values)
        for t_name in ['jaccard_k10', 'spearman', 'kendall']:
            if tests[t_name]['p'] is not None:
                rank = sorted_p.index(tests[t_name]['p']) + 1
                m_tests = len(p_values)
                tests[t_name]['holm_corrected_p'] = min(
                    tests[t_name]['p'] * (m_tests - rank + 1), 1.0
                )
                tests[t_name]['holm_significant'] = bool(
                    tests[t_name]['holm_corrected_p'] < 0.05
                )

    # Selection frequency
    def selection_freq(rankings, k):
        counts = defaultdict(int)
        for r in rankings:
            for f in r[:k]:
                counts[f] += 1
        return {f: c for f, c in counts.items() if c == k_folds}

    realise_freq = {k: selection_freq(realise_rankings, k) for k in K_VALUES}
    shap_freq = {k: selection_freq(shap_rankings, k) for k in K_VALUES}

    results = {
        'experiment': 'E5',
        'realise_jaccard': {str(k): v for k, v in realise_jac.items()},
        'shap_jaccard': {str(k): v for k, v in shap_jac.items()},
        'rfe_jaccard': {str(k): v for k, v in rfe_jac.items()},
        'realise_spearman_mean': float(np.mean(realise_spear_pairs)),
        'realise_spearman_std': float(np.std(realise_spear_pairs, ddof=1)),
        'realise_kendall_mean': float(np.mean(realise_kend_pairs)),
        'realise_kendall_std': float(np.std(realise_kend_pairs, ddof=1)),
        'shap_spearman_mean': float(np.mean(shap_spear_pairs)),
        'shap_spearman_std': float(np.std(shap_spear_pairs, ddof=1)),
        'shap_kendall_mean': float(np.mean(shap_kend_pairs)),
        'shap_kendall_std': float(np.std(shap_kend_pairs, ddof=1)),
        'rfe_spearman_mean': float(np.mean(rfe_spear_pairs)),
        'rfe_spearman_std': float(np.std(rfe_spear_pairs, ddof=1)),
        'rfe_kendall_mean': float(np.mean(rfe_kend_pairs)),
        'rfe_kendall_std': float(np.std(rfe_kend_pairs, ddof=1)),
        'wilcoxon_tests': tests,
        'realise_selection_freq': {str(k): v for k, v in realise_freq.items()},
        'shap_selection_freq': {str(k): v for k, v in shap_freq.items()},
    }

    print(f"\n  Jaccard@10: REALISE={realise_jac[PRIMARY_K]['mean']:.4f}±{realise_jac[PRIMARY_K]['std']:.4f}, "
          f"SHAP={shap_jac[PRIMARY_K]['mean']:.4f}±{shap_jac[PRIMARY_K]['std']:.4f}")
    for t_name, t in tests.items():
        if t.get('holm_significant') is not None:
            print(f"  {t_name}: p={t['p']:.4f}, Holm p={t['holm_corrected_p']:.4f}, "
                  f"significant={t['holm_significant']}, effect={t['effect_size']:.3f}")

    with open(RESULTS / 'e5' / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


# ═══════════════════════════════════════════════════════════════
# T6: E8 — Ablation Study (per-fold)
# ═══════════════════════════════════════════════════════════════
def run_e8_ablation(X_train, y_train, X_test, y_test,
                     feature_names, folds, class_names):
    print("\n" + "=" * 60)
    print("T6: E8 — Ablation Study (Per-Fold)")
    print("=" * 60)

    variants = {
        'SHAP-only':     (1.00, 0.00, 0.00, 0.00),
        'w/o Domain':    (0.50, 0.38, 0.00, 0.12),
        'w/o Cost':      (0.44, 0.33, 0.22, 0.00),
        'w/o Psi':       (0.57, 0.00, 0.29, 0.14),
        'REALISE full':  (0.40, 0.30, 0.20, 0.10),
    }

    D_vec = np.array([DOMAIN[fn] for fn in feature_names])
    C_vec = np.array([COST[fn] for fn in feature_names])
    m = len(feature_names)

    # Recompute per-fold SHAP (shared with T4)
    all_fold_shap_ranks = []
    all_fold_phi = []
    for fold_i in range(N_FOLDS):
        train_idx, val_idx = folds[fold_i]
        X_ft = X_train[train_idx]
        y_ft = y_train[train_idx]
        clf = make_classifier()
        clf.fit(X_ft, y_ft)

        idx = np.random.RandomState(RANDOM_STATE + fold_i).choice(
            len(X_ft), min(SHAP_SAMPLE, len(X_ft)), replace=False
        )
        shap_vals = compute_shap_cached(clf, X_ft[idx], feature_names, fold_idx=fold_i)
        if shap_vals.ndim == 3:
            phi = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            phi = np.abs(shap_vals).mean(axis=0)
        phi = phi / (phi.max() or 1)

        ranks = np.zeros(m, dtype=int)
        for rank, fi in enumerate(np.argsort(phi)[::-1]):
            ranks[fi] = rank

        all_fold_phi.append(phi)
        all_fold_shap_ranks.append(ranks)

    psi_vec = compute_psi(all_fold_shap_ranks, m)

    ablation_results = {}
    for var_name, (alpha, beta, gamma, delta) in variants.items():
        all_fold_scores = []
        for fold_i in range(N_FOLDS):
            S = (alpha * all_fold_phi[fold_i] + beta * psi_vec +
                 gamma * D_vec - delta * C_vec)
            all_fold_scores.append(S)

        # Consensus
        consensus = np.mean(all_fold_scores, axis=0)
        top10_idx = np.argsort(consensus)[::-1][:PRIMARY_K]

        # Train and evaluate
        X_tr = X_train[:, top10_idx]
        X_te = X_test[:, top10_idx]
        clf = make_classifier()
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        metrics = evaluate(y_test, y_pred, class_names)

        # Cross-fold Jaccard
        rankings = []
        for s in all_fold_scores:
            rankings.append([feature_names[i] for i in np.argsort(s)[::-1][:PRIMARY_K]])

        jac_pairs = []
        for i in range(len(rankings)):
            for j in range(i + 1, len(rankings)):
                si, sj = set(rankings[i]), set(rankings[j])
                jac_pairs.append(len(si & sj) / len(si | sj))

        ablation_results[var_name] = {
            'alpha': alpha, 'beta': beta, 'gamma': gamma, 'delta': delta,
            'macro_f1': metrics['macro_f1'],
            'accuracy': metrics['accuracy'],
            'jaccard_mean': float(np.mean(jac_pairs)),
            'jaccard_std': float(np.std(jac_pairs, ddof=1)),
            'top10_features': [feature_names[i] for i in top10_idx],
        }
        print(f"  {var_name}: Macro-F1={metrics['macro_f1']:.4f}, "
              f"Jaccard={np.mean(jac_pairs):.4f}±{np.std(jac_pairs, ddof=1):.4f}")

    # Critical check: does Ψ hurt or help?
    full_j = ablation_results['REALISE full']['jaccard_mean']
    no_psi_j = ablation_results['w/o Psi']['jaccard_mean']
    print(f"\n  ⚠️  CRITICAL CHECK: Full={full_j:.4f}, w/o Ψ={no_psi_j:.4f}, "
          f"Δ={full_j - no_psi_j:+.4f}")
    if full_j < no_psi_j:
        print("  🚨 Ψ TERM IS COUNTERPRODUCTIVE — needs owner decision!")

    with open(RESULTS / 'e8' / 'results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)

    return ablation_results


# ═══════════════════════════════════════════════════════════════
# T7 + T11: E6 Practicality + E7 Sensitivity
# ═══════════════════════════════════════════════════════════════
def run_e6_e7_practicality(e1_results, e2_results, e4_results,
                            X_test, y_test, feature_names, folds, class_names):
    print("\n" + "=" * 60)
    print("T7/T11: E6 Practicality + E7 Sensitivity")
    print("=" * 60)

    # E7: Sensitivity analysis
    configs = {
        'Balanced':             (0.40, 0.30, 0.20, 0.10),
        'Stability-Heavy':      (0.30, 0.45, 0.15, 0.10),
        'Practical-Heavy':      (0.30, 0.25, 0.20, 0.25),
        'Explainability-Heavy': (0.35, 0.25, 0.30, 0.10),
    }

    D_vec = np.array([DOMAIN[fn] for fn in feature_names])
    C_vec = np.array([COST[fn] for fn in feature_names])
    m = len(feature_names)

    all_fold_phi = []
    all_fold_shap_ranks = []
    for fold_i in range(N_FOLDS):
        train_idx, val_idx = folds[fold_i]
        X_ft = X_train[train_idx]
        y_ft = y_train[train_idx]
        clf = make_classifier()
        clf.fit(X_ft, y_ft)
        idx = np.random.RandomState(RANDOM_STATE + fold_i).choice(
            len(X_ft), min(SHAP_SAMPLE, len(X_ft)), replace=False
        )
        shap_vals = compute_shap_cached(clf, X_ft[idx], feature_names, fold_idx=fold_i)
        if shap_vals.ndim == 3:
            phi = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            phi = np.abs(shap_vals).mean(axis=0)
        phi = phi / (phi.max() or 1)
        all_fold_phi.append(phi)
        ranks = np.zeros(m, dtype=int)
        for rank, fi in enumerate(np.argsort(phi)[::-1]):
            ranks[fi] = rank
        all_fold_shap_ranks.append(ranks)

    psi_vec = compute_psi(all_fold_shap_ranks, m)

    sensitivity = {}
    balanced_top10 = None

    for cfg_name, (alpha, beta, gamma, delta) in configs.items():
        all_fold_scores = []
        for fold_i in range(N_FOLDS):
            S = (alpha * all_fold_phi[fold_i] + beta * psi_vec +
                 gamma * D_vec - delta * C_vec)
            all_fold_scores.append(S)
        consensus = np.mean(all_fold_scores, axis=0)
        top10_idx = np.argsort(consensus)[::-1][:PRIMARY_K]

        X_tr = X_train[:, top10_idx]
        X_te = X_test[:, top10_idx]
        clf = make_classifier()
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        metrics = evaluate(y_test, y_pred, class_names)

        top10_features = [feature_names[i] for i in top10_idx]

        if cfg_name == 'Balanced':
            balanced_top10 = set(top10_features)

        jacc_vs_balanced = (len(set(top10_features) & balanced_top10) /
                            len(set(top10_features) | balanced_top10)
                            if balanced_top10 else 1.0)

        sensitivity[cfg_name] = {
            'alpha': alpha, 'beta': beta, 'gamma': gamma, 'delta': delta,
            'macro_f1': metrics['macro_f1'],
            'accuracy': metrics['accuracy'],
            'jaccard_vs_balanced': round(float(jacc_vs_balanced), 4),
            'top10_features': top10_features,
        }
        print(f"  {cfg_name}: Macro-F1={metrics['macro_f1']:.4f}, "
              f"Jaccard vs Balanced={jacc_vs_balanced:.4f}")

    with open(RESULTS / 'e7' / 'results.json', 'w') as f:
        json.dump(sensitivity, f, indent=2)

    # E6: Practicality summary (compile from E1, E2, E4)
    practicality = {
        'experiment': 'E6',
        'full_feature': {
            'n_features': len(feature_names),
            'macro_f1': e1_results['macro_f1'],
            'model_size_mb': e1_results['model_size_mb'],
            'train_time_s': e1_results['train_time_s'],
            'cost_low': sum(1 for fn in feature_names if COST_CATEGORY[fn] == 'Low'),
            'cost_med': sum(1 for fn in feature_names if COST_CATEGORY[fn] == 'Medium'),
            'cost_high': sum(1 for fn in feature_names if COST_CATEGORY[fn] == 'High'),
        },
        'realise_k10': {
            'n_features': PRIMARY_K,
            'macro_f1': e4_results['top10_macro_f1'],
            'features': e4_results['top10_features'],
            'cost_low': e4_results['cost_low'],
            'cost_med': e4_results['cost_med'],
            'cost_high': e4_results['cost_high'],
            'amortised_lat_us': e4_results['top10_amortised_lat_us'],
        },
        'rfe_k10': {},
    }

    # Get RFE k=10 from E2 results
    rfe_k10 = e2_results.get(f'RFE_k{PRIMARY_K}', {})
    practicality['rfe_k10'] = {
        'n_features': PRIMARY_K,
        'macro_f1': rfe_k10.get('macro_f1', None),
        'cost_low': rfe_k10.get('cost_low', None),
        'cost_med': rfe_k10.get('cost_med', None),
        'cost_high': rfe_k10.get('cost_high', None),
    }

    with open(RESULTS / 'e6' / 'results.json', 'w') as f:
        json.dump(practicality, f, indent=2)

    return sensitivity, practicality


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("REALISE v2 — Experiment Runner")
    print(f"Random state: {RANDOM_STATE}")
    t_start = time.time()

    # Load data
    print("\nLoading data...")
    X_train, y_train, X_test, y_test, feature_names, folds, class_names = load_data()
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"  Features: {len(feature_names)}")
    print(f"  Fold sizes: {[len(f[0]) for f in folds]} train / {[len(f[1]) for f in folds]} val")

    # T2: E1 Baseline
    e1_clf, e1_results = run_e1_baseline(
        X_train, y_train, X_test, y_test, feature_names, class_names
    )

    # T3: E2/E3 Baselines
    e2_results = run_e2_e3_baselines(
        X_train, y_train, X_test, y_test, feature_names, class_names
    )

    # T4: E4 REALISE
    e4_results = run_e4_realise(
        X_train, y_train, X_test, y_test, feature_names, folds, class_names
    )

    # T5: E5 Stability
    e5_results = run_e5_stability(
        e4_results, e2_results, feature_names, class_names
    )

    # T6: E8 Ablation
    e8_results = run_e8_ablation(
        X_train, y_train, X_test, y_test, feature_names, folds, class_names
    )

    # T7+T11: E6 Practicality + E7 Sensitivity
    e6_results, e7_results = run_e6_e7_practicality(
        e1_results, e2_results, e4_results,
        X_test, y_test, feature_names, folds, class_names
    )

    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"ALL EXPERIMENTS COMPLETE — {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"{'='*60}")

    # Summary
    print("\n─── RESULTS SUMMARY ───")
    print(f"E1 Full-feature: Macro-F1 = {e1_results['macro_f1']:.4f}")
    for key in [f'SHAP_k{PRIMARY_K}', f'RFE_k{PRIMARY_K}']:
        if key in e2_results:
            print(f"E2 {key}: Macro-F1 = {e2_results[key]['macro_f1']:.4f}")
    print(f"E4 REALISE k=10: Macro-F1 = {e4_results['top10_macro_f1']:.4f}")
    j10 = e5_results['realise_jaccard'][str(PRIMARY_K)]['mean']
    j10_shap = e5_results['shap_jaccard'][str(PRIMARY_K)]['mean']
    print(f"E5 Jaccard@10: REALISE={j10:.4f}, SHAP={j10_shap:.4f}")

    for t_name, t in e5_results['wilcoxon_tests'].items():
        sig = "✓ SIG" if t.get('holm_significant') else "✗ ns"
        print(f"  Wilcoxon {t_name}: p={t['p']:.4f} {sig}")

    print(f"E8 Ablation: REALISE full Jaccard = {e8_results['REALISE full']['jaccard_mean']:.4f}")
    print(f"E7 Sensitivity: ΔMacro-F1 = {max(s['macro_f1'] for s in e7_results.values()) - min(s['macro_f1'] for s in e7_results.values()):.4f}")
