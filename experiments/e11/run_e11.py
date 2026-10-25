#!/usr/bin/env python3
"""
REALISE — E11' : Observability-constrained feature selection (documented profiles)

Sensor profiles (per-frame field availability), derived from the Linux nl80211 UAPI
(include/uapi/linux/nl80211.h, fetched 25 Oct 2026):
  * P-monitor  : monitor mode + radiotap (AWID3 capture condition) -> all 11 features.
  * P-managed  : managed-mode client. Per-frame userspace data = frame bytes
                 (NL80211_ATTR_FRAME via NL80211_CMD_FRAME / MLME events), receive
                 frequency, host receive time, and - "depending on the driver
                 capabilities" - NL80211_ATTR_RX_SIGNAL_DBM. No per-frame rate/PHY/
                 airtime (rate exists only as station-level last unicast data rx rate).
                 -> header fields + host inter-arrival + RSSI  (7 features)
  * P-managed-strict : as P-managed but without RSSI (driver does not report it) (5 features)

Experiments:
  Part 1  profile ceilings: DT on all features of each profile (held-out + chronological).
  Part 2  survival: each method's UNCONSTRAINED top-7 (from feat11 E2/E4) intersected with
          the profile; retrain on the survivors (held-out + chronological).
  Part 3  constrained selection inside P-managed at k=3,5: each method ranks only the
          profile's features; REALISE re-scored per fold with D, C restricted to the profile.
Outputs: experiments/feat11/e11/results_e11.json
"""
import os, sys, json, time, warnings
os.environ["REALISE_FEATSET"] = "11"
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments" / "e9"))
import run_experiments as rx  # noqa: E402
import run_e9prime as e9      # noqa: E402

OUT = ROOT / "experiments" / "feat11" / "e11"; OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / "results_e11.json"
RS = 42
F11 = e9.FEAT11
HEADER = ["wlan.fc.subtype", "frame.len", "wlan.duration"]
TIMING = ["frame.time_delta", "frame.time_delta_displayed"]
RSSI = ["radiotap.dbm_antsignal", "wlan_radio.signal_dbm"]
PROFILES = {"P-monitor": F11,
            "P-managed": HEADER + TIMING + RSSI,
            "P-managed-strict": HEADER + TIMING}
SOURCES = {
  "nl80211.h NL80211_CMD_FRAME": "RX notification of mgmt frames not processed in kernel; NL80211_ATTR_FRAME = frame contents incl. header; NL80211_ATTR_WIPHY_FREQ; optional NL80211_ATTR_RX_HW_TIMESTAMP",
  "nl80211.h NL80211_ATTR_RX_SIGNAL_DBM": "signal strength in dBm; added to received frames 'depending on the driver capabilities'",
  "nl80211.h NL80211_CMD_DEAUTHENTICATE/DISASSOCIATE": "MLME notifications for deauth/disassoc frames",
  "nl80211.h NL80211_CMD_UNPROT_DEAUTHENTICATE/DISASSOCIATE": "unprotected deauth/disassoc dropped when MFP in use",
  "nl80211.h NL80211_STA_INFO_RX_BITRATE": "last unicast DATA frame rx rate (station level, not per management frame)",
}
results = {"profiles": PROFILES, "sources": SOURCES,
           "notes": ["frame.len in AWID3 (tshark) includes the radiotap header; a managed client observes the "
                     "802.11 length, i.e. a per-device constant offset. Treated as available.",
                     "frame.time_delta* on a managed client are host-clock inter-arrival times between frames "
                     "delivered to userspace (a subset of air frames). Treated as available; semantics differ.",
                     "Frame-level observability (a client sees only frames addressed to it / its BSS) is NOT "
                     "simulated here; this experiment constrains features, not frames."]}


def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
def save(): RES.write_text(json.dumps(results, indent=2, default=float))


def unconstrained_top7():
    e2 = json.load(open(ROOT / "experiments/feat11/e2/results.json"))
    e4 = json.load(open(ROOT / "experiments/feat11/e4/results.json"))
    return {"REALISE": e4["top10_features"], "SHAP-only": e2["SHAP_k7"]["features"],
            "RFE": e2["RFE_k7"]["features"], "MI": e2["MI_k7"]["features"], "RF": e2["RF_k7"]["features"]}


# ---------------- held-out (random 80/20, processed_11) ----------------
def heldout_block(feature_sets):
    Xtr, ytr, Xte, yte, fn, folds, cn = rx.load_data()
    out = {}
    for key, feats in feature_sets.items():
        idx = [fn.index(f) for f in feats]
        m = rx.evaluate(yte, rx.make_classifier().fit(Xtr[:, idx], ytr).predict(Xte[:, idx]), cn)
        out[key] = {"features": feats, "macro_f1": m["macro_f1"],
                    "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()}}
        log(f"  heldout {key:40s} n={len(feats)} F1={m['macro_f1']:.4f}")
    return out, (Xtr, ytr, fn, folds)


def constrained_rankings(Xtr, ytr, fn, folds, feats):
    """Rank `feats` with each method, using only those columns."""
    idx = [fn.index(f) for f in feats]
    X = Xtr[:, idx]
    m = len(feats)
    ranks = {}
    full = rx.make_classifier().fit(X, ytr)
    ranks["SHAP-only"] = e9.shap_importance(full, X, RS)
    ranks["RFE"] = e9.rfe_scores(X, ytr, RS)
    ranks["MI"] = rx.compute_feature_importance(None, X, ytr, feats, method="mi")
    ranks["RF"] = rx.compute_feature_importance(None, X, ytr, feats, method="rf")
    phis = []
    for i, (tr, _) in enumerate(folds):
        clf = rx.make_classifier().fit(X[tr], ytr[tr])
        phis.append(e9.shap_importance(clf, X[tr], RS + i))
    psi = e9.psi([e9.ranks_of(p) for p in phis], m)
    D = np.array([rx.DOMAIN[f] for f in feats]); C = np.array([rx.COST[f] for f in feats])
    ranks["REALISE"] = np.mean([0.4 * p + 0.3 * psi + 0.2 * D - 0.1 * C for p in phis], axis=0)
    return {k: [feats[i] for i in np.argsort(v)[::-1]] for k, v in ranks.items()}


# ---------------- chronological (e9 raw) ----------------
def chrono_block(feature_sets):
    df = e9.load()
    y = df["y"].values.astype(np.int64)
    tr, _ = e9.chrono_masks(df)
    tri, tei = np.where(tr)[0], np.where(~tr)[0]
    out = {}
    for key, feats in feature_sets.items():
        X = df[feats].to_numpy(np.float32)
        a, b = e9.prep(X[tri], X[tei]); del X
        ev = e9.evaluate(y[tei], e9.dt().fit(a, y[tri]).predict(b)); del a, b
        out[key] = {"features": feats, "macro_f1": ev["macro_f1"], "per_class_f1": ev["per_class_f1"]}
        log(f"  chrono  {key:40s} n={len(feats)} F1={ev['macro_f1']:.4f}")
    return out


def main():
    t0 = time.time()
    top7 = unconstrained_top7()
    sets = {}
    # Part 1: profile ceilings
    for p, feats in PROFILES.items():
        sets[f"ceiling|{p}"] = feats
    # Part 2: survival
    surv = {}
    for p, avail in PROFILES.items():
        if p == "P-monitor":
            continue
        for meth, t in top7.items():
            kept = [f for f in t if f in avail]
            surv[f"{meth}|{p}"] = {"kept": kept, "lost": [f for f in t if f not in avail],
                                   "survival": len(kept) / len(t)}
            sets[f"survivors|{meth}|{p}"] = kept
    results["part2_survival"] = surv
    for k, v in surv.items():
        log(f"survival {k:30s} {len(v['kept'])}/7 lost={v['lost']}")
    save()

    log("held-out block ...")
    ho, (Xtr, ytr, fn, folds) = heldout_block(sets)
    # Part 3: constrained selection in P-managed
    log("constrained rankings in P-managed ...")
    cr = constrained_rankings(Xtr, ytr, fn, folds, PROFILES["P-managed"])
    results["part3_constrained_rankings"] = cr
    del Xtr, ytr
    sets3 = {f"constrained|{meth}|k{k}": r[:k] for meth, r in cr.items() for k in (3, 5)}
    ho3, _ = heldout_block(sets3)
    ho.update(ho3)
    results["heldout"] = ho
    save()

    log("chronological block ...")
    allsets = {**sets, **sets3}
    # de-duplicate identical feature sets to save time
    uniq, alias = {}, {}
    for k, v in allsets.items():
        key = tuple(sorted(v))
        if key in uniq:
            alias[k] = uniq[key]
        else:
            uniq[key] = k
    ch = chrono_block({k: allsets[k] for k in uniq.values()})
    for k, src in alias.items():
        ch[k] = {**ch[src], "same_as": src}
    results["chrono"] = ch
    results["runtime_min"] = round((time.time() - t0) / 60, 1)
    save()
    log(f"DONE {results['runtime_min']} min -> {RES}")


if __name__ == "__main__":
    main()
