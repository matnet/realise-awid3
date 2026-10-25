#!/usr/bin/env python3
"""
REALISE v2 — E9' : Chronological block split + positional-leakage 2x2 (RQ6)

Design (AWID3 records each attack once -> no leave-one-capture-out possible):
  * Per recording (attack folder), rows are ordered by (file_idx, row_in_file),
    which is monotonic in frame.time_epoch (verified in Phase 1).
  * Chronological split: one time cut per recording, placed at the 70th
    percentile (in time order) of that recording's ATTACK rows. Everything
    before the cut -> train, everything from the cut onwards -> test.
    ("train on the past, test on the future"; both sides contain attacks.)
  * Random split: stratified 70/30 row-level split (what most AWID3 papers do).
  * 2x2: {15 features, 17 = 15 + frame.number + frame.time_relative} x {random, chrono}.

Part B — selection stability across time (chronological train set only):
  * Chrono-train of each recording is cut into 5 contiguous time blocks (quintiles).
  * On each block: DT -> SHAP (TreeExplainer, 50k sample) -> per-block SHAP-only,
    REALISE (alpha..delta, Psi over blocks), RFE (linear SVC, 50k sample) rankings.
  * Cross-block Jaccard@k, Spearman, Kendall per method.
  * Each method's consensus top-10 trained on chrono-train, tested on chrono-test.

Preprocessing is fit on the training side only (median imputation + StandardScaler).
Outputs: experiments/e9/results_e9prime.json, logs/e9prime.log
"""
import json, time, sys, warnings, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
import shap

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "e9_raw"
OUT = ROOT / "experiments" / "e9" / ("results_e9prime_feat11.json" if os.environ.get("REALISE_FEATSET", "15") == "11" else "results_e9prime.json")
sys.path.insert(0, str(ROOT / "experiments"))
from run_experiments import DOMAIN, COST, COST_CATEGORY  # noqa: E402

RS = 42
FEAT15 = ["frame.len", "frame.time_delta", "frame.time_delta_displayed",
          "radiotap.datarate", "radiotap.dbm_antsignal", "radiotap.timestamp.ts",
          "wlan.duration", "wlan.fc.subtype", "wlan_radio.duration",
          "wlan_radio.data_rate", "wlan_radio.end_tsf", "wlan_radio.signal_dbm",
          "wlan_radio.start_tsf", "wlan_radio.phy", "wlan_radio.timestamp"]
POS = ["frame.number", "frame.time_relative"]
FEAT17 = FEAT15 + POS
TSF = ["radiotap.timestamp.ts", "wlan_radio.timestamp", "wlan_radio.start_tsf", "wlan_radio.end_tsf"]
FEAT11 = [f for f in FEAT15 if f not in TSF]
import os
MODE11 = os.environ.get("REALISE_FEATSET", "15") == "11"
FEAT_B = FEAT11 if MODE11 else FEAT15          # feature set for Part B
PART_A_SETS = ([("11feat", FEAT11), ("13feat_positional", FEAT11 + POS)] if MODE11
               else [("15feat", FEAT15), ("17feat_positional", FEAT17)])
TOPK = 7 if MODE11 else 10
LABEL_MAP = {"Normal": "Normal", "Deauth": "Flooding", "Disas": "Flooding",
             "(Re)Assoc": "State", "RogueAP": "Impersonation", "Evil_Twin": "Impersonation"}
CLASSES = ["Flooding", "Impersonation", "Normal", "State"]
ALPHA, BETA, GAMMA, DELTA = 0.40, 0.30, 0.20, 0.10
SHAP_SAMPLE = 50_000
N_BLOCKS = 5
KS = [3, 5, 7] if os.environ.get("REALISE_FEATSET", "15") == "11" else [5, 10]
results = {}


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def save():
    OUT.write_text(json.dumps(results, indent=2, default=float))


def load():
    """Memory-lean loader: float32 features, int8 label codes, no string columns."""
    lab_code = {k: i for i, k in enumerate(LABEL_MAP)}  # raw label -> small int
    parts, recs = [], []
    for ri, d in enumerate(sorted(p for p in RAW.iterdir() if p.is_dir())):
        recs.append(d.name)
        for f in sorted(d.glob("*.parquet")):
            t = pd.read_parquet(f, columns=FEAT17 + ["Label", "file_idx", "row_in_file"])
            t = t[t["Label"].notna()]
            out = t[FEAT17].astype(np.float32)
            out["raw"] = t["Label"].map(lab_code).astype(np.int8)
            out["rec"] = np.int8(ri)
            out["file_idx"] = t["file_idx"].astype(np.int16)
            out["row_in_file"] = t["row_in_file"].astype(np.int32)
            parts.append(out)
    df = pd.concat(parts, ignore_index=True)
    del parts
    results["dropped_unlabelled_rows"] = 31  # malformed multi-line CSV rows in AWID3 (counted in Phase 1)
    raw_names = list(LABEL_MAP)
    y4 = np.array([CLASSES.index(LABEL_MAP[n]) for n in raw_names], np.int8)
    df["y"] = y4[df["raw"].values]
    df["is_attack"] = df["raw"].values != raw_names.index("Normal")
    df = df.sort_values(["rec", "file_idx", "row_in_file"]).reset_index(drop=True)
    df.attrs["recs"] = recs
    return df


def chrono_masks(df):
    """Per recording: cut at 70th pct (time order) of attack rows."""
    train = np.zeros(len(df), bool)
    cuts = {}
    recs = df.attrs["recs"]
    for ri, g in df.groupby("rec", sort=False):
        rec = recs[ri]
        pos = g.index.values  # already time ordered
        att = pos[g["is_attack"].values]
        cut = att[int(0.7 * len(att))]
        train[pos[pos < cut]] = True
        cuts[rec] = {"n_rows": int(len(pos)), "n_attack": int(len(att)),
                     "train_rows": int((pos < cut).sum()),
                     "train_attack": int((att < cut).sum()),
                     "test_attack": int((att >= cut).sum())}
    return train, cuts


def prep(Xtr, Xte):
    """Train-only median impute + standardise, in place on float32 copies."""
    Xtr = np.array(Xtr, np.float32); Xte = np.array(Xte, np.float32)
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        med = np.nanmedian(col); med = 0.0 if np.isnan(med) else med
        col[np.isnan(col)] = med
        c2 = Xte[:, j]; c2[np.isnan(c2)] = med
        mu, sd = col.mean(dtype=np.float64), col.std(dtype=np.float64) or 1.0
        col -= mu; col /= sd; c2 -= mu; c2 /= sd
    return Xtr, Xte


def dt():
    return DecisionTreeClassifier(max_depth=15, class_weight="balanced", random_state=RS)


def evaluate(y, p):
    f1s = f1_score(y, p, labels=range(4), average=None, zero_division=0)
    return {"macro_f1": float(f1s.mean()), "accuracy": float(accuracy_score(y, p)),
            "per_class_f1": {c: float(v) for c, v in zip(CLASSES, f1s)},
            "cm": confusion_matrix(y, p, labels=range(4)).tolist()}


def shap_importance(clf, X, seed):
    idx = np.random.RandomState(seed).choice(len(X), min(SHAP_SAMPLE, len(X)), replace=False)
    sv = shap.TreeExplainer(clf).shap_values(X[idx])
    sv = np.array(sv)
    imp = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 and sv.shape[1] == X.shape[1] else \
        np.abs(sv).mean(axis=tuple(i for i in range(sv.ndim) if sv.shape[i] != X.shape[1]))
    return imp / (imp.max() or 1)


def rfe_scores(X, y, seed):
    idx = np.random.RandomState(seed).choice(len(X), min(50_000, len(X)), replace=False)
    r = RFE(SVC(kernel="linear", random_state=RS), n_features_to_select=1, step=1).fit(X[idx], y[idx])
    s = 1.0 / r.ranking_
    return s / s.max()


def psi(rank_list, m):
    k = len(rank_list)
    out = np.zeros(m)
    for f in range(m):
        d = sum(abs(rank_list[i][f] - rank_list[j][f]) for i in range(k) for j in range(i + 1, k))
        out[f] = 1 - (2 / (k * (k - 1))) * (d / (m - 1))
    return out


def ranks_of(score):
    r = np.empty(len(score), int)
    r[np.argsort(score)[::-1]] = np.arange(len(score))
    return r


def stability(rankings, m):
    """rankings: list of score vectors -> pairwise Jaccard@k, Spearman, Kendall (full ranking)."""
    out = {f"jaccard@{k}": [] for k in KS}
    out["spearman"], out["kendall"] = [], []
    for i in range(len(rankings)):
        for j in range(i + 1, len(rankings)):
            for k in KS:
                a = set(np.argsort(rankings[i])[::-1][:k]); b = set(np.argsort(rankings[j])[::-1][:k])
                out[f"jaccard@{k}"].append(len(a & b) / len(a | b))
            out["spearman"].append(spearmanr(rankings[i], rankings[j])[0])
            out["kendall"].append(kendalltau(rankings[i], rankings[j])[0])
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "pairs": [float(x) for x in v]}
            for k, v in out.items()}


def main():
    t0 = time.time()
    log("loading e9_raw ...")
    df = load()
    y = df["y"].values.astype(np.int64)
    log(f"rows={len(df):,} class counts={dict(zip(CLASSES, np.bincount(y, minlength=4).tolist()))}")
    chrono_train, cuts = chrono_masks(df)
    results["design"] = {"chrono_cut": "70th pct of attack rows per recording (time order)",
                         "random_split": "stratified 70/30, random_state=42",
                         "classifier": "DecisionTree(max_depth=15, class_weight=balanced)",
                         "prep": "train-only median impute + StandardScaler", "cuts": cuts,
                         "n_rows": int(len(df)),
                         "chrono_train_class_counts": np.bincount(y[chrono_train], minlength=4).tolist(),
                         "chrono_test_class_counts": np.bincount(y[~chrono_train], minlength=4).tolist()}
    save()

    # ---------------- Part A: 2x2 ----------------
    rnd_tr, rnd_te = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y, random_state=RS)
    splits = {"random": (rnd_tr, rnd_te),
              "chrono": (np.where(chrono_train)[0], np.where(~chrono_train)[0])}
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    if len(prev.get("part_a_2x2", {})) == 4:
        results["part_a_2x2"] = prev["part_a_2x2"]; log("Part A loaded from previous run")
    else:
        results["part_a_2x2"] = {}
    for fs_name, feats in ([] if len(results["part_a_2x2"]) == 4 else PART_A_SETS):
        X_all = df[feats].to_numpy(np.float32)
        for sp_name, (tr, te) in splits.items():
            Xtr, Xte = prep(X_all[tr], X_all[te])
            clf = dt().fit(Xtr, y[tr])
            res = evaluate(y[te], clf.predict(Xte))
            del Xtr, Xte
            imp = dict(zip(feats, clf.feature_importances_.round(4).tolist()))
            res["gini_importance"] = imp
            res["n_train"], res["n_test"] = int(len(tr)), int(len(te))
            results["part_a_2x2"][f"{fs_name}|{sp_name}"] = res
            log(f"A {fs_name:18s} {sp_name:7s} macroF1={res['macro_f1']:.4f} "
                f"perclass={ {k: round(v, 4) for k, v in res['per_class_f1'].items()} }"
                + (f" pos_gini={imp.get('frame.number', 0) + imp.get('frame.time_relative', 0):.3f}" if fs_name != "15feat" else ""))
            save()
        del X_all

    # ---------------- Part B: selection stability across time blocks ----------------
    X15 = df[FEAT_B].to_numpy(np.float32)
    tr_idx, te_idx = splits["chrono"]
    rec_tr = df["rec"].values[tr_idx]
    is_att = df["is_attack"].values
    del df
    Xtr, Xte = prep(X15[tr_idx], X15[te_idx])
    del X15
    ytr, yte = y[tr_idx], y[te_idx]
    # Blocks span each recording's ACTIVE segment in chrono-train (first attack frame -> cut),
    # because the pre-attack part of every AWID3 recording is 100% Normal.
    # Rows before the active segment get block=-1 (still used to train the final top-10 models).
    block = np.full(len(tr_idx), -1, int)
    att_tr = is_att[tr_idx]
    for rec in np.unique(rec_tr):
        p = np.where(rec_tr == rec)[0]  # time ordered within recording
        first = p[np.argmax(att_tr[p])]
        p = p[p >= first]
        block[p] = np.minimum((np.arange(len(p)) * N_BLOCKS) // len(p), N_BLOCKS - 1)
    m = len(FEAT_B)
    D = np.array([DOMAIN[f] for f in FEAT_B]); C = np.array([COST[f] for f in FEAT_B])
    shap_imps, rfe_imps, blocks_info = [], [], []
    for b in range(N_BLOCKS):
        bi = np.where(block == b)[0]
        yb = ytr[bi]
        clf = dt().fit(Xtr[bi], yb)
        shap_imps.append(shap_importance(clf, Xtr[bi], RS + b))
        rfe_imps.append(rfe_scores(Xtr[bi], yb, RS + b))
        blocks_info.append({"block": b, "n": int(len(bi)), "class_counts": np.bincount(yb, minlength=4).tolist()})
        log(f"B block {b}: n={len(bi):,} classes={np.bincount(yb, minlength=4).tolist()}")
    psi_vec = psi([ranks_of(s) for s in shap_imps], m)
    realise = [ALPHA * s + BETA * psi_vec + GAMMA * D - DELTA * C for s in shap_imps]
    methods = {"REALISE": realise, "SHAP-only": shap_imps, "RFE": rfe_imps}
    results["part_b_block_stability"] = {"blocks": blocks_info, "psi": psi_vec.tolist(), "methods": {}}
    for name, scores in methods.items():
        st = stability(scores, m)
        cons = np.mean(scores, axis=0)
        top10 = np.argsort(cons)[::-1][:TOPK]
        clf = dt().fit(Xtr[:, top10], ytr)
        ev = evaluate(yte, clf.predict(Xte[:, top10]))
        feats = [FEAT_B[i] for i in top10]
        results["part_b_block_stability"]["methods"][name] = {
            "stability": st, "consensus_top10": feats,
            "high_cost": sum(COST_CATEGORY[f] == "High" for f in feats),
            "domain_mean": float(np.mean([DOMAIN[f] for f in feats])),
            "chrono_test": ev,
            "per_block_top10": [[FEAT_B[i] for i in np.argsort(s)[::-1][:TOPK]] for s in scores]}
        log(f"B {name:9s} " + " ".join(f"J@{k}={st[f'jaccard@{k}']['mean']:.3f}" for k in KS) + " "
            f"rho={st['spearman']['mean']:.3f} tau={st['kendall']['mean']:.3f} "
            f"chronoF1={ev['macro_f1']:.4f} highcost={results['part_b_block_stability']['methods'][name]['high_cost']}")
        save()
    results["runtime_min"] = round((time.time() - t0) / 60, 1)
    save()
    log(f"DONE in {results['runtime_min']} min -> {OUT}")


if __name__ == "__main__":
    main()
