#!/usr/bin/env python3
"""
REALISE — E11'-B : Frame-level observability of a managed-mode client (simulation on AWID3)

E11' constrained FEATURES; this constrains FRAMES. For each attack recording:
  * Victim client C = the non-AP station that receives the most attack frames
    (most frequent unicast wlan.ra among attack frames, excluding addresses seen as a
    beacon transmitter). Top-3 candidates are reported for transparency.
  * View V1 "MAC-filter": frames a managed-mode NIC accepts = wlan.ra == C, or wlan.ra
    group-addressed (I/G bit set, incl. broadcast). Frames with no RA use wlan.da.
  * View V2 "userspace-mgmt": V1 restricted to management frames (wlan.fc.type == 0);
    in managed mode only management frames reach userspace with an 802.11 header
    (data frames are delivered decapsulated).
  * Inter-arrival features are RECOMPUTED over the observed stream (frame.time_epoch diffs),
    because a client cannot see the frames it does not receive.
Metrics:
  (a) coverage of attack / normal frames per class under V1, V2;
  (b) chronological detection (cut at 70th pct of OBSERVED attack frames per recording) with
      P-managed (7) and P-monitor (11) features, trained and tested on the observed view;
      reference = all frames (monitor view) with the same features.
Output: experiments/feat11/e11/results_e11_frames.json
"""
import os, sys, json, time, warnings
os.environ["REALISE_FEATSET"] = "11"
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "e9"))
import run_e9prime as e9  # noqa: E402

RAW, ADDR = ROOT / "data" / "e9_raw", ROOT / "data" / "e11_addr"
OUT = ROOT / "experiments" / "feat11" / "e11" / "results_e11_frames.json"
F11 = e9.FEAT11
PMAN = ["wlan.fc.subtype", "frame.len", "wlan.duration", "frame.time_delta",
        "frame.time_delta_displayed", "radiotap.dbm_antsignal", "wlan_radio.signal_dbm"]
LMAP, CLASSES = e9.LABEL_MAP, e9.CLASSES
results = {"design": __doc__.strip()}


def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
def save(): OUT.write_text(json.dumps(results, indent=2, default=float))


_IG = {f"{i:02x}": bool(i & 1) for i in range(256)}
_IG.update({k.upper(): v for k, v in _IG.items()})


def group_addr(s):
    """I/G bit of first octet (vectorised)."""
    return s.str.slice(0, 2).map(_IG).fillna(False).astype(bool)


def load_recording(rec):
    parts = []
    for f in sorted((RAW / rec).glob("*.parquet")):
        a = pd.read_parquet(f, columns=F11 + ["frame.time_epoch", "Label", "file_idx", "row_in_file"])
        b = pd.read_parquet(ADDR / rec / f.name, columns=["wlan.ra", "wlan.da", "wlan.ta", "wlan.bssid", "wlan.fc.type"])
        assert len(a) == len(b), f
        a = pd.concat([a.reset_index(drop=True), b.reset_index(drop=True)], axis=1)
        parts.append(a[a["Label"].notna()])
    d = pd.concat(parts, ignore_index=True).sort_values(["file_idx", "row_in_file"]).reset_index(drop=True)
    for c in ["wlan.ra", "wlan.da", "wlan.ta", "wlan.bssid"]:
        d[c] = d[c].astype(str).replace({"nan": None, "None": None, "<NA>": None})
    d["rx"] = d["wlan.ra"].fillna(d["wlan.da"])
    d["is_att"] = d["Label"].astype(str) != "Normal"
    return d


def pick_victim(d):
    beacon_tx = set(d.loc[(d["wlan.fc.type"] == 0) & (d["wlan.fc.subtype"] == 8), "wlan.ta"].dropna().unique())
    rx = d.loc[d["is_att"], "rx"].dropna()
    rx = rx[~group_addr(rx)]
    rx = rx[~rx.isin(beacon_tx)]
    vc = rx.value_counts()
    return (vc.index[0] if len(vc) else None), vc.head(3).to_dict(), len(beacon_tx)


def observed_stream(d, victim, view):
    rx = d["rx"].fillna("")
    m = (rx == victim) | group_addr(rx)
    if view == "V2":
        m &= d["wlan.fc.type"] == 0
    o = d[m].copy()
    dt = o["frame.time_epoch"].diff().fillna(0.0).clip(lower=0)
    o["frame.time_delta"] = dt.values
    o["frame.time_delta_displayed"] = dt.values
    return o


def chrono_eval(frames, feats):
    """frames: list of per-recording DataFrames (time-ordered). Cut per recording."""
    tr_parts, te_parts = [], []
    for o in frames:
        att = np.where(o["is_att"].values)[0]
        if len(att) < 10:
            continue
        cut = att[int(0.7 * len(att))]
        tr_parts.append(o.iloc[:cut]); te_parts.append(o.iloc[cut:])
    tr, te = pd.concat(tr_parts), pd.concat(te_parts)
    ytr = np.array([CLASSES.index(LMAP[x]) for x in tr["Label"].astype(str)])
    yte = np.array([CLASSES.index(LMAP[x]) for x in te["Label"].astype(str)])
    a, b = e9.prep(tr[feats].to_numpy(np.float32), te[feats].to_numpy(np.float32))
    ev = e9.evaluate(yte, e9.dt().fit(a, ytr).predict(b))
    ev["n_train"], ev["n_test"] = int(len(tr)), int(len(te))
    ev["test_class_counts"] = np.bincount(yte, minlength=4).tolist()
    ev.pop("cm", None)
    return ev


def main():
    t0 = time.time()
    recs = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    views = {"V1": [], "V2": []}  # monitor view reference = E11' (results_e11.json)
    results["recordings"] = {}
    for rec in recs:
        d = load_recording(rec)
        victim, top3, n_ap = pick_victim(d)
        info = {"victim": victim, "victim_candidates": top3, "n_beacon_transmitters": n_ap,
                "n_frames": int(len(d)), "n_attack": int(d["is_att"].sum())}
        for v in ("V1", "V2"):
            o = observed_stream(d, victim, v)
            info[v] = {"frames": int(len(o)), "frame_coverage": float(len(o) / len(d)),
                       "attack_frames": int(o["is_att"].sum()),
                       "attack_coverage": float(o["is_att"].sum() / max(1, d["is_att"].sum())),
                       "normal_coverage": float((~o["is_att"]).sum() / max(1, (~d["is_att"]).sum()))}
            o = o[F11 + ["Label", "is_att"]].copy(); o["Label"] = o["Label"].astype("category")
            views[v].append(o)
        results["recordings"][rec] = info
        log(f"{rec}: victim={victim} att={info['n_attack']} | V1 att_cov={info['V1']['attack_coverage']:.3f} "
            f"frames={info['V1']['frame_coverage']:.3f} | V2 att_cov={info['V2']['attack_coverage']:.3f} "
            f"frames={info['V2']['frame_coverage']:.3f}")
        save()
        del d
    results["detection_chrono"] = {}
    for v, frames in views.items():
        for fs_name, feats in (("P-managed", PMAN), ("P-monitor", F11)):
            ev = chrono_eval(frames, feats)
            results["detection_chrono"][f"{v}|{fs_name}"] = ev
            log(f"{v:11s} {fs_name:9s} F1={ev['macro_f1']:.4f} per-class={ {k: round(x, 3) for k, x in ev['per_class_f1'].items()} } "
                f"test={ev['test_class_counts']}")
            save()
    results["runtime_min"] = round((time.time() - t0) / 60, 1)
    save(); log(f"DONE {results['runtime_min']} min")


if __name__ == "__main__":
    main()
