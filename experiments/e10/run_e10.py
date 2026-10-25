#!/usr/bin/env python3
"""
REALISE v2 — E10: Random-Constant Control Experiment
Tests whether REALISE's stability gain is from domain knowledge
or merely from adding fold-invariant constants.

Replaces D(f) and C(f) with random vectors ~ Uniform[0,1],
20 seeds, runs full per-fold pipeline, reports:
- Jaccard distribution vs REALISE
- Domain coherence side-effects
- High-cost feature counts under random vectors
"""
import sys, os, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import shap

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / 'data' / 'processed'
SHAP_DIR = ROOT / 'shap_cache'
RESULTS = ROOT / 'experiments' / 'e10'

RANDOM_STATE = 42
N_FOLDS = 5
SHAP_SAMPLE = 50_000
PRIMARY_K = 10
if os.environ.get('REALISE_FEATSET', '15') == '11':
    DATA = ROOT / 'data' / 'processed_11'
    SHAP_DIR = ROOT / 'shap_cache_11'
    RESULTS = ROOT / 'experiments' / 'feat11' / 'e10'
    PRIMARY_K = 7
N_SEEDS = 20

# Domain & Cost scores (real values, for comparison)
REAL_DOMAIN = {
    'wlan.fc.subtype': 1.00, 'frame.time_delta': 0.90,
    'frame.time_delta_displayed': 0.85, 'wlan.duration': 0.85,
    'wlan_radio.phy': 0.80, 'frame.len': 0.75,
    'radiotap.datarate': 0.70, 'radiotap.dbm_antsignal': 0.65,
    'wlan_radio.signal_dbm': 0.65, 'wlan_radio.duration': 0.60,
    'wlan_radio.data_rate': 0.55, 'radiotap.timestamp.ts': 0.30,
    'wlan_radio.timestamp': 0.30, 'wlan_radio.end_tsf': 0.25,
    'wlan_radio.start_tsf': 0.25,
}
REAL_COST = {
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


def compute_psi(all_fold_ranks, m):
    k = len(all_fold_ranks)
    psi = np.zeros(m)
    for fi in range(m):
        sum_diff = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                sum_diff += abs(all_fold_ranks[i][fi] - all_fold_ranks[j][fi])
        psi[fi] = 1.0 - (2.0 / (k * (k - 1))) * (sum_diff / (m - 1))
    return psi


def compute_shap_cached(clf, X_sample, feature_names, fold_idx=None, seed_offset=0):
    import hashlib
    cache_key = hashlib.md5(
        f"{fold_idx}_{seed_offset}_{X_sample.shape}_{RANDOM_STATE}".encode()
    ).hexdigest()[:12]
    cache_file = SHAP_DIR / f'shap_e10_{cache_key}.npy'
    if cache_file.exists():
        return np.load(cache_file)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = np.array(sv)
    np.save(cache_file, sv)
    return sv


def main():
    print("=" * 60)
    print("E10: Random-Constant Control Experiment")
    print("=" * 60)

    # Load data
    train = pd.read_parquet(DATA / 'awid3_mgmt_15feat.parquet')
    X_train = train.drop(columns=['label']).values
    y_train = train['label'].values
    feature_names = train.drop(columns=['label']).columns.tolist()
    m = len(feature_names)

    # Load folds
    import json
    with open(DATA / 'folds.json') as f:
        folds_data = json.load(f)
    folds = []
    for i in range(N_FOLDS):
        fd = folds_data[f'fold_{i}']
        folds.append((np.array(fd['train']), np.array(fd['val'])))

    D_real = np.array([REAL_DOMAIN[fn] for fn in feature_names])
    C_real = np.array([REAL_COST[fn] for fn in feature_names])

    # ── REALISE with real D,C (baseline) ──
    print("\n─── REALISE (real D,C) ───")
    alpha, beta, gamma, delta = 0.40, 0.30, 0.20, 0.10

    all_fold_shap_ranks = []
    all_fold_phi = []
    for fold_i in range(N_FOLDS):
        train_idx, _ = folds[fold_i]
        X_ft = X_train[train_idx]
        y_ft = y_train[train_idx]
        clf = DecisionTreeClassifier(max_depth=15, class_weight='balanced', random_state=RANDOM_STATE)
        clf.fit(X_ft, y_ft)
        idx = np.random.RandomState(RANDOM_STATE + fold_i).choice(
            len(X_ft), min(SHAP_SAMPLE, len(X_ft)), replace=False
        )
        sv = compute_shap_cached(clf, X_ft[idx], feature_names, fold_idx=fold_i)
        if sv.ndim == 3:
            phi = np.abs(sv).mean(axis=(0, 2))
        else:
            phi = np.abs(sv).mean(axis=0)
        phi = phi / (phi.max() or 1)
        all_fold_phi.append(phi)
        ranks = np.zeros(m, dtype=int)
        for r, fi in enumerate(np.argsort(phi)[::-1]):
            ranks[fi] = r
        all_fold_shap_ranks.append(ranks)

    psi_vec = compute_psi(all_fold_shap_ranks, m)

    # REALISE full Jaccard
    realise_rankings_full = []
    for fold_i in range(N_FOLDS):
        S = alpha * all_fold_phi[fold_i] + beta * psi_vec + gamma * D_real - delta * C_real
        realise_rankings_full.append([feature_names[i] for i in np.argsort(S)[::-1][:PRIMARY_K]])

    def jaccard_from_rankings(rankings):
        pairs = []
        for i in range(len(rankings)):
            for j in range(i + 1, len(rankings)):
                si, sj = set(rankings[i]), set(rankings[j])
                pairs.append(len(si & sj) / len(si | sj) if len(si | sj) > 0 else 1.0)
        return np.mean(pairs), np.std(pairs, ddof=1)

    realise_j_mean, realise_j_std = jaccard_from_rankings(realise_rankings_full)
    print(f"  REALISE Jaccard: {realise_j_mean:.4f} ± {realise_j_std:.4f}")

    # ── Random-constant runs (20 seeds) ──
    print(f"\n─── Random-Constant ({N_SEEDS} seeds) ───")
    random_results = []
    for seed in range(N_SEEDS):
        rng = np.random.RandomState(seed)
        D_rand = rng.uniform(0, 1, m)
        C_rand = rng.uniform(0, 1, m)

        rankings_rand = []
        for fold_i in range(N_FOLDS):
            S = alpha * all_fold_phi[fold_i] + beta * psi_vec + gamma * D_rand - delta * C_rand
            rankings_rand.append([feature_names[i] for i in np.argsort(S)[::-1][:PRIMARY_K]])

        j_mean, j_std = jaccard_from_rankings(rankings_rand)

        # Domain coherence: mean domain score of selected top-10
        top10_features = set()
        for r in rankings_rand:
            top10_features.update(r)
        # Consensus: most frequent across folds
        from collections import Counter
        all_selected = [f for r in rankings_rand for f in r]
        consensus_10 = [f for f, _ in Counter(all_selected).most_common(PRIMARY_K)]

        domain_mean = np.mean([REAL_DOMAIN[f] for f in consensus_10])
        high_cost_count = sum(1 for f in consensus_10 if COST_CATEGORY[f] == 'High')

        random_results.append({
            'seed': seed,
            'jaccard_mean': float(j_mean),
            'jaccard_std': float(j_std),
            'domain_mean': float(domain_mean),
            'high_cost_count': high_cost_count,
            'consensus_features': consensus_10,
        })

    # ── Analysis ──
    jaccards = [r['jaccard_mean'] for r in random_results]
    match_count = sum(1 for j in jaccards if j >= realise_j_mean)
    match_frac = match_count / N_SEEDS

    print(f"\n─── Results ───")
    print(f"  REALISE Jaccard: {realise_j_mean:.4f} ± {realise_j_std:.4f}")
    print(f"  Random Jaccard: {np.mean(jaccards):.4f} ± {np.std(jaccards, ddof=1):.4f}")
    print(f"  Random range: [{min(jaccards):.4f}, {max(jaccards):.4f}]")
    print(f"  Seeds matching/exceeding REALISE: {match_count}/{N_SEEDS} ({match_frac:.1%})")

    real_domain_total = np.mean([REAL_DOMAIN[f] for f in realise_rankings_full[0]])
    real_high_cost = sum(1 for f in realise_rankings_full[0] if COST_CATEGORY[f] == 'High')

    rand_domain_mean = np.mean([r['domain_mean'] for r in random_results])
    rand_high_mean = np.mean([r['high_cost_count'] for r in random_results])

    print(f"\n  REALISE domain mean: {real_domain_total:.4f}, high-cost: {real_high_cost}")
    print(f"  Random domain mean: {rand_domain_mean:.4f}, high-cost: {rand_high_mean:.1f}")
    print(f"  Domain penalty: {real_domain_total - rand_domain_mean:+.4f}")
    print(f"  Cost penalty (extra high-cost): {rand_high_mean - real_high_cost:+.1f}")

    output = {
        'experiment': 'E10',
        'realise_jaccard_mean': float(realise_j_mean),
        'realise_jaccard_std': float(realise_j_std),
        'random_jaccard_mean': float(np.mean(jaccards)),
        'random_jaccard_std': float(np.std(jaccards, ddof=1)),
        'random_jaccard_range': [float(min(jaccards)), float(max(jaccards))],
        'seeds_matching': match_count,
        'seeds_total': N_SEEDS,
        'match_fraction': float(match_frac),
        'realise_domain_mean': float(real_domain_total),
        'realise_high_cost_count': real_high_cost,
        'random_domain_mean': float(rand_domain_mean),
        'random_high_cost_mean': float(rand_high_mean),
        'per_seed_results': random_results,
        'interpretation': (
            f"Random constants {'DO' if match_frac > 0.5 else 'do NOT'} match REALISE's stability "
            f"({match_frac:.1%} of seeds). "
            f"Random vectors produce subsets with {rand_domain_mean - real_domain_total:+.2f} lower "
            f"mean domain score and {rand_high_mean - real_high_cost:+.1f} more high-cost features. "
            f"{'The stability gain IS attributable to domain knowledge, not just fold-invariance.' if match_frac < 0.5 else 'Random constants partially replicate the stability gain, but at the cost of domain coherence.'}"
        ),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / 'results.json', 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {RESULTS / 'results.json'}")


if __name__ == '__main__':
    main()
