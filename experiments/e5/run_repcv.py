#!/usr/bin/env python3
"""
REALISE v2 — E5' : Repeated cross-validation statistics (fixes underpowered 5-fold Wilcoxon)

Why: an exact two-sided Wilcoxon test with n=5 has minimum p = 0.0625, so the
original E5 could never reach p<0.05. Here:
  * 10 repeats x 5-fold stratified CV (different shuffles) on the original
    leakage-audited 15-feature training set (data/processed/awid3_mgmt_15feat.parquet).
  * Per fold: DT -> SHAP (50k), RFE (linear SVC, 50k), MI (100k), RF (100k) importance.
  * Per repeat: Psi from the 5 SHAP rankings -> REALISE per-fold scores.
  * Stability unit = one repeat (mean pairwise Jaccard@5/@10, Spearman, Kendall over its
    5 folds) -> n=10 per method -> paired Wilcoxon (exact) + Holm + bootstrap 95% CI.
  * Performance unit = one fold (top-10 DT macro-F1 on the held-out fold) -> n=50 ->
    Nadeau-Bengio corrected resampled t-test (n_test/n_train = 1/4) + Holm.
Checkpointed per fold to experiments/e5/repcv_folds.json (resumable).
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, kendalltau, wilcoxon, t as tdist
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments" / "e9"))
from run_experiments import load_data, DOMAIN, COST  # noqa: E402
from run_e9prime import dt, shap_importance, rfe_scores, psi, ranks_of  # noqa: E402

RS = 42
import os
MODE11 = os.environ.get("REALISE_FEATSET", "15") == "11"
N_REPEATS, N_FOLDS, TOPK = 10, 5, (7 if MODE11 else 10)
PROC = ROOT / "data" / ("processed_11" if MODE11 else "processed")
ALPHA, BETA, GAMMA, DELTA = 0.40, 0.30, 0.20, 0.10
_ED = ROOT / "experiments" / ("feat11/e5" if MODE11 else "e5")
_ED.mkdir(parents=True, exist_ok=True)
CKPT = _ED / "repcv_folds.json"
OUT = _ED / "results_repcv.json"
METHODS = ["REALISE", "SHAP-only", "RFE", "MI", "RF"]
JMETRICS = (["jaccard@3", "jaccard@5", "jaccard@7"] if MODE11 else ["jaccard@5", "jaccard@10"]) + ["spearman", "kendall"]


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def fold_importances(X, y, tr, seed):
    Xtr, ytr = X[tr], y[tr]
    clf = dt().fit(Xtr, ytr)
    out = {"shap": shap_importance(clf, Xtr, seed).tolist(),
           "rfe": rfe_scores(Xtr, ytr, seed).tolist()}
    idx = np.random.RandomState(seed).choice(len(Xtr), min(100_000, len(Xtr)), replace=False)
    mi = mutual_info_classif(Xtr[idx], ytr[idx], random_state=seed)
    out["mi"] = (mi / (mi.max() or 1)).tolist()
    rf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1).fit(Xtr[idx], ytr[idx])
    out["rf"] = (rf.feature_importances_ / rf.feature_importances_.max()).tolist()
    return out


def topk_f1(X, y, tr, va, score):
    top = np.argsort(score)[::-1][:TOPK]
    clf = dt().fit(X[tr][:, top], y[tr])
    return float(f1_score(y[va], clf.predict(X[va][:, top]), average="macro"))


def run_fold(X, y, tr, va, seed):
    t0 = time.time()
    imp = fold_importances(X, y, tr, seed)
    # performance for score-independent methods now; REALISE needs Psi (after repeat)
    perf = {"SHAP-only": topk_f1(X, y, tr, va, np.array(imp["shap"])),
            "RFE": topk_f1(X, y, tr, va, np.array(imp["rfe"])),
            "MI": topk_f1(X, y, tr, va, np.array(imp["mi"])),
            "RF": topk_f1(X, y, tr, va, np.array(imp["rf"]))}
    return {"imp": imp, "perf": perf, "sec": round(time.time() - t0, 1)}


def pair_stats(scores):
    KS_ = (3, 5, 7) if MODE11 else (5, 10)
    J = {k: [] for k in KS_}; rho, tau = [], []
    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            a, b = np.asarray(scores[i]), np.asarray(scores[j])
            for k in KS_:
                acc = J[k]
                A = set(np.argsort(a)[::-1][:k]); B = set(np.argsort(b)[::-1][:k])
                acc.append(len(A & B) / len(A | B))
            rho.append(spearmanr(a, b)[0]); tau.append(kendalltau(a, b)[0])
    out = {f"jaccard@{k}": float(np.mean(v)) for k, v in J.items()}
    out.update(spearman=float(np.nanmean(rho)), kendall=float(np.nanmean(tau)))
    return out


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def nb_ttest(d, ratio=0.25):
    d = np.asarray(d); J = len(d); var = d.var(ddof=1)
    if var == 0:
        return float("nan"), 1.0
    tstat = d.mean() / np.sqrt((1 / J + ratio) * var)
    return float(tstat), float(2 * tdist.sf(abs(tstat), J - 1))


def boot_ci(d, n=10_000):
    rng = np.random.RandomState(RS); d = np.asarray(d)
    bs = rng.choice(d, (n, len(d)), replace=True).mean(axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    import pandas as pd
    tr = pd.read_parquet(PROC / "awid3_mgmt_15feat.parquet")
    y = tr["label"].to_numpy(np.int64)
    X = tr.drop(columns=["label"]).to_numpy(np.float32)
    del tr
    log(f"train set {X.shape}, classes {np.bincount(y).tolist()}")
    ck = json.loads(CKPT.read_text()) if CKPT.exists() else {}
    m = X.shape[1]
    D = np.array([DOMAIN[f] for f in json.load(open(PROC / "feature_names.json"))])
    C = np.array([COST[f] for f in json.load(open(PROC / "feature_names.json"))])
    for r in range(N_REPEATS):
        skf = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=RS + r).split(np.zeros(len(y)), y))
        todo = [f for f in range(N_FOLDS) if f"{r}_{f}" not in ck]
        if todo:
            outs = Parallel(n_jobs=2, backend="loky", max_nbytes="1M")(
                delayed(run_fold)(X, y, skf[f][0], skf[f][1], RS + 100 * r + f) for f in todo)
            for f, o in zip(todo, outs):
                ck[f"{r}_{f}"] = o
                log(f"repeat {r} fold {f}: {o['sec']}s perf={ {k: round(v, 4) for k, v in o['perf'].items()} }")
        # REALISE for this repeat
        shap_r = [np.array(ck[f"{r}_{f}"]["imp"]["shap"]) for f in range(N_FOLDS)]
        psi_vec = psi([ranks_of(s) for s in shap_r], m)
        for f in range(N_FOLDS):
            key = f"{r}_{f}"
            if "REALISE" not in ck[key]["perf"]:
                S = ALPHA * shap_r[f] + BETA * psi_vec + GAMMA * D - DELTA * C
                ck[key]["imp"]["realise"] = S.tolist()
                ck[key]["perf"]["REALISE"] = topk_f1(X, y, skf[f][0], skf[f][1], S)
        CKPT.write_text(json.dumps(ck))
        log(f"repeat {r} done; REALISE F1s={[round(ck[f'{r}_{f}']['perf']['REALISE'], 4) for f in range(N_FOLDS)]}")

    # ---------------- statistics ----------------
    keymap = {"REALISE": "realise", "SHAP-only": "shap", "RFE": "rfe", "MI": "mi", "RF": "rf"}
    stab = {meth: [] for meth in METHODS}
    for r in range(N_REPEATS):
        for meth in METHODS:
            stab[meth].append(pair_stats([ck[f"{r}_{f}"]["imp"][keymap[meth]] for f in range(N_FOLDS)]))
    perf = {meth: [ck[f"{r}_{f}"]["perf"][meth] for r in range(N_REPEATS) for f in range(N_FOLDS)] for meth in METHODS}
    res = {"design": {"repeats": N_REPEATS, "folds": N_FOLDS, "k": TOPK,
                      "stability_unit": "repeat (n=10)", "performance_unit": "fold (n=50)",
                      "rank_corr": "Spearman/Kendall on full 15-feature score vectors"},
           "summary": {}, "tests_stability": {}, "tests_performance": {}}
    for meth in METHODS:
        res["summary"][meth] = {
            **{k: {"mean": float(np.mean([s[k] for s in stab[meth]])), "std": float(np.std([s[k] for s in stab[meth]], ddof=1))}
               for k in JMETRICS},
            "macro_f1": {"mean": float(np.mean(perf[meth])), "std": float(np.std(perf[meth], ddof=1))}}
    for metric in JMETRICS:
        ps, rows = [], {}
        for base in METHODS[1:]:
            a = np.array([s[metric] for s in stab["REALISE"]]); b = np.array([s[metric] for s in stab[base]])
            d = a - b
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)
            rows[base] = {"mean_diff": float(d.mean()), "ci95": boot_ci(d), "p": p,
                          "wins": int((d > 0).sum()), "ties": int(np.isclose(d, 0).sum())}
            ps.append(p)
        for base, ph in zip(METHODS[1:], holm(ps)):
            rows[base]["p_holm"] = ph
        res["tests_stability"][metric] = rows
    ps, rows = [], {}
    for base in METHODS[1:]:
        d = np.array(perf["REALISE"]) - np.array(perf[base])
        tstat, p = nb_ttest(d)
        rows[base] = {"mean_diff": float(d.mean()), "ci95": boot_ci(d), "t": tstat, "p": p}
        ps.append(p)
    for base, ph in zip(METHODS[1:], holm(ps)):
        rows[base]["p_holm"] = ph
    res["tests_performance"]["macro_f1"] = rows
    OUT.write_text(json.dumps(res, indent=2))
    log(f"DONE -> {OUT}")
    for meth, s in res["summary"].items():
        log(f"{meth:9s} J@k={s[f'jaccard@{TOPK}']['mean']:.3f} rho={s['spearman']['mean']:.3f} "
            f"tau={s['kendall']['mean']:.3f} F1={s['macro_f1']['mean']:.4f}")


if __name__ == "__main__":
    main()
