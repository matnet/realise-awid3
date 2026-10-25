#!/usr/bin/env python3
"""
E11' robustness: is P-managed >= P-monitor stable?
 (1) chronological cut at the 60/70/80th percentile of attack frames x 3 DT seeds;
 (2) which monitor-only radio field causes the gap: P-managed + one radio field (cut 0.7);
 (3) 5-fold CV on the random-split training set (processed_11), per profile.
Output: experiments/feat11/e11/results_e11_robust.json
"""
import os, sys, json, time, warnings
os.environ["REALISE_FEATSET"] = "11"
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments" / "e9"))
import run_e9prime as e9          # noqa
import run_experiments as rx      # noqa
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

OUT = ROOT / "experiments/feat11/e11/results_e11_robust.json"
F11 = e9.FEAT11
PMAN = ["wlan.fc.subtype", "frame.len", "wlan.duration", "frame.time_delta",
        "frame.time_delta_displayed", "radiotap.dbm_antsignal", "wlan_radio.signal_dbm"]
STRICT = PMAN[:5]
RADIO = [f for f in F11 if f not in PMAN]
PROF = {"P-monitor": F11, "P-managed": PMAN, "P-managed-strict": STRICT}
R = {"radio_fields": RADIO}
def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)
def save(): OUT.write_text(json.dumps(R, indent=2, default=float))
def dt(seed): return DecisionTreeClassifier(max_depth=15, class_weight="balanced", random_state=seed)


def chrono_masks_q(df, q):
    tr = np.zeros(len(df), bool)
    for _, g in df.groupby("rec", sort=False):
        pos = g.index.values
        att = pos[g["is_attack"].values]
        cut = att[int(q * len(att))]
        tr[pos[pos < cut]] = True
    return tr


def main():
    df = e9.load(); y = df["y"].values.astype(np.int64)
    R["chrono"] = {}
    sets = dict(PROF)
    for f in RADIO:
        sets[f"P-managed+{f}"] = PMAN + [f]
    for q in (0.6, 0.7, 0.8):
        tr = chrono_masks_q(df, q); tri, tei = np.where(tr)[0], np.where(~tr)[0]
        for name, feats in sets.items():
            if q != 0.7 and name not in PROF:
                continue
            X = df[feats].to_numpy(np.float32); a, b = e9.prep(X[tri], X[tei]); del X
            for s in (42, 7, 2026):
                p = dt(s).fit(a, y[tri]).predict(b)
                f1 = f1_score(y[tei], p, average="macro")
                imp = f1_score(y[tei], p, labels=[e9.CLASSES.index("Impersonation")], average="macro")
                R["chrono"].setdefault(f"q{q}|{name}", []).append({"seed": s, "macro_f1": f1, "imp_f1": imp})
                log(f"q={q} {name:45s} seed={s} F1={f1:.4f} Imp={imp:.3f}")
            del a, b; save()
    del df
    # 5-fold CV on random-split training set
    Xtr, ytr, Xte, yte, fn, folds, cn = rx.load_data(); del Xte, yte
    R["cv5"] = {}
    for name, feats in PROF.items():
        idx = [fn.index(f) for f in feats]
        for i, (a, b) in enumerate(folds):
            p = rx.make_classifier().fit(Xtr[a][:, idx], ytr[a]).predict(Xtr[b][:, idx])
            R["cv5"].setdefault(name, []).append(f1_score(ytr[b], p, average="macro"))
        log(f"cv5 {name:20s} {np.mean(R['cv5'][name]):.4f} +- {np.std(R['cv5'][name]):.4f}")
        save()
    log("DONE")


if __name__ == "__main__":
    main()
