#!/usr/bin/env python3
"""
Robustness to the classifier: re-evaluate the key results with RandomForest and LightGBM.
  A) chronological test of the time-block consensus top-7 subsets (REALISE, SHAP-only, RFE)   [Paper 1, Table chrono]
  B) feature profiles P-monitor / P-managed / P-managed-strict, chrono q=0.6/0.7/0.8 + random [Paper 2]
  C) 2x2 positional-leakage control: 11 vs 11+positional, random 70/30 vs chrono              [Paper 1, Table e9]
  D) held-out (random 80/20, processed_11) k=7 subsets of REALISE / SHAP-only / RFE / MI / RF  [Paper 1, Table static]
Resumable: finished keys are skipped. Output: experiments/feat11/multiclf/results_multiclf.json
"""
import os, sys, json, time, warnings
os.environ["REALISE_FEATSET"] = "11"
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments" / "e9"))
import run_e9prime as e9   # noqa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier

OUT = ROOT / "experiments/feat11/multiclf"; OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / "results_multiclf.json"
R = json.loads(RES.read_text()) if RES.exists() else {}
R["design"] = {"RF": "RandomForest(n_estimators=50, max_depth=20, max_samples=0.1, class_weight=balanced_subsample)",
               "LGBM": "LightGBM(n_estimators=200, lr=0.1, num_leaves=63, class_weight=balanced)",
               "prep": "train-only median impute + StandardScaler (as E9')"}
F11 = e9.FEAT11
PMAN = ["wlan.fc.subtype", "frame.len", "wlan.duration", "frame.time_delta",
        "frame.time_delta_displayed", "radiotap.dbm_antsignal", "wlan_radio.signal_dbm"]
PROF = {"P-monitor": F11, "P-managed": PMAN, "P-managed-strict": PMAN[:5]}
CL = e9.CLASSES


def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)
def save(): RES.write_text(json.dumps(R, indent=2, default=float))


def make(name):
    if name == "RF":
        return RandomForestClassifier(n_estimators=50, max_depth=20, max_samples=0.1,
                                      class_weight="balanced_subsample", n_jobs=6, random_state=42)
    return LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, class_weight="balanced",
                          n_jobs=6, verbose=-1, random_state=42)


def run(key, Xtr, ytr, Xte, yte):
    out = {}
    for c in ("RF", "LGBM"):
        k = f"{key}|{c}"
        if k in R:
            out[c] = R[k]; continue
        t = time.time()
        p = make(c).fit(Xtr, ytr).predict(Xte)
        f1s = f1_score(yte, p, average=None, labels=range(4))
        R[k] = {"macro_f1": float(f1s.mean()), "per_class_f1": dict(zip(CL, map(float, f1s))),
                "fit_s": round(time.time() - t, 1)}
        log(f"{k:60s} F1={f1s.mean():.4f} Imp={f1s[CL.index('Impersonation')]:.3f} ({R[k]['fit_s']}s)")
        save(); out[c] = R[k]
    return out


def done(key): return all(f"{key}|{c}" in R for c in ("RF", "LGBM"))


def masks(df, q):
    tr = np.zeros(len(df), bool)
    for _, g in df.groupby("rec", sort=False):
        pos = g.index.values; att = pos[g["is_attack"].values]
        tr[pos[pos < att[int(q * len(att))]]] = True
    return tr


def main():
    t0 = time.time()
    m = json.load(open(ROOT / "experiments/e9/results_e9prime_feat11.json"))["part_b_block_stability"]["methods"]
    top7 = {k: v["consensus_top10"][:7] for k, v in m.items()}
    R["chrono_top7_subsets"] = top7
    df = e9.load(); y = df["y"].values.astype(np.int64)
    rnd_tr, rnd_te = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y, random_state=42)
    ch = {q: masks(df, q) for q in (0.6, 0.7, 0.8)}

    def block(key, feats, tr, te):
        if done(key): return
        X = df[feats].to_numpy(np.float32)
        a, b = e9.prep(X[tr], X[te]); del X
        run(key, a, y[tr], b, y[te]); del a, b

    c7 = (np.where(ch[0.7])[0], np.where(~ch[0.7])[0])
    # A) chrono top-7 subsets
    for meth, feats in top7.items():
        block(f"A_chrono_top7|{meth}", feats, *c7)
    # B) profiles
    for pn, feats in PROF.items():
        for q in (0.6, 0.7, 0.8):
            block(f"B_profile|{pn}|chrono_q{q}", feats, np.where(ch[q])[0], np.where(~ch[q])[0])
        block(f"B_profile|{pn}|random70", feats, rnd_tr, rnd_te)
    # C) 2x2
    for fs, feats in (("11", F11), ("13pos", F11 + e9.POS)):
        block(f"C_2x2|{fs}|random70", feats, rnd_tr, rnd_te)
        block(f"C_2x2|{fs}|chrono", feats, *c7)
    del df
    # D) held-out k=7 (processed_11)
    import run_experiments as rx
    e2 = json.load(open(ROOT / "experiments/feat11/e2/results.json"))
    e4 = json.load(open(ROOT / "experiments/feat11/e4/results.json"))
    subs = {"Full": None, "REALISE": e4["top10_features"], "SHAP-only": e2["SHAP_k7"]["features"],
            "RFE": e2["RFE_k7"]["features"], "MI": e2["MI_k7"]["features"], "RF": e2["RF_k7"]["features"]}
    if not all(done(f"D_heldout_k7|{k}") for k in subs):
        Xtr, ytr, Xte, yte, fn, folds, cn = rx.load_data()
        assert list(cn) == CL, cn
        for k, feats in subs.items():
            if done(f"D_heldout_k7|{k}"): continue
            idx = list(range(len(fn))) if feats is None else [fn.index(f) for f in feats]
            run(f"D_heldout_k7|{k}", Xtr[:, idx], ytr, Xte[:, idx], yte)
    R["runtime_min_last"] = round((time.time() - t0) / 60, 1); save()
    log("DONE")


if __name__ == "__main__":
    main()
