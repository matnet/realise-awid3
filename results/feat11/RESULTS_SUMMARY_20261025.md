# REALISE — Fasa 2 Results (11-feature, TSF-free) — 25 Oct 2026

Source JSONs: `experiments/feat11/e*/results.json`, `experiments/feat11/e5/results_repcv.json`,
`experiments/e9/results_e9prime_feat11.json`, `experiments/e9/results_e9prime.json` (15-feat),
`experiments/e9/results_e9prime_tsf_diag.json`.
k grid {3,5,7,11}; primary k = 7. DT(max_depth=15, balanced). Note: master run exited 1 only at the final
summary print (pre-existing e6/e7 tuple-swap bug); all result JSONs were written.

## TSF diagnostic (why 15 → 11)
|ρ| with time order: frame.number 1.00, frame.time_relative 1.00, wlan_radio.timestamp/start_tsf/end_tsf 1.00,
radiotap.timestamp.ts 0.90; all others ≤ 0.24.

## E9′ 2×2 (positional leakage × split), chronological cut = 70th pct of attack rows per recording
| Features | Random 70/30 | Chronological |
|---|---|---|
| 15 (with TSF) | 0.9950 | 0.8028 |
| 17 (15 + frame.number, time_relative) | 0.9951 | 0.8695 |
| **11 (TSF-free)** | **0.9740** | **0.8929** |
| 13 (11 + positional) | 0.9916 | **0.5785** |
Clean leakage signature at 11/13: positional features inflate random (+0.018) and collapse chrono (−0.314).

## E1/E2/E4 (held-out test, k=7)
Full 11: 0.9752 · REALISE 0.9749 · SHAP 0.9742 · MI 0.9742 · RF 0.9745 · RFE 0.9676.
REALISE top-7: wlan_radio.data_rate, wlan.fc.subtype, frame.len, wlan.duration, radiotap.dbm_antsignal, frame.time_delta, wlan_radio.signal_dbm (4 Low / 3 Medium cost).

## E5′ repeated CV (10×5)
Macro-F1 (n=50 folds): REALISE 0.978±0.006 (highest); diff vs SHAP +0.0048, RFE +0.0191, MI +0.0034, RF +0.0031 — bootstrap CIs exclude 0, Nadeau–Bengio corrected p = 0.09–0.32 (n.s. after Holm).
Stability (n=10 repeats, Wilcoxon + Holm), REALISE minus baseline:
- vs SHAP-only: J@3 +0.204 (p_holm .008, 10/10), J@5 +0.147 (.008, 10/10), J@7 −0.108 (.008, SHAP better), ρ −0.006 (ns), τ −0.010 (ns)
- vs RFE: J@5 +0.216 (.008); ρ −0.160 (.027, RFE better); J@3, J@7, τ ns
- MI, RF more stable than REALISE on all metrics (filter/ensemble importances are near-deterministic)

## E9′ Part B — time-block stability + chronological test (k=7)
| Method | J@3 | J@5 | J@7 | ρ | τ | Chrono Macro-F1 | Imp. F1 | Domain |
|---|---|---|---|---|---|---|---|---|
| REALISE | 0.460 | 0.595 | 0.614 | 0.575 | 0.462 | **0.9143** | 0.871 | **0.779** |
| SHAP-only | 0.310 | 0.557 | 0.717 | 0.605 | 0.476 | 0.9121 | 0.873 | 0.729 |
| RFE | 0.520 | 0.629 | 0.711 | 0.737 | 0.600 | 0.8722 | 0.870 | 0.743 |

## E7 sensitivity (no longer flat)
Balanced = Stability-heavy (0.9749, J=1.0); Practical-heavy & Explainability-heavy change subset (J=0.75 vs Balanced, F1 0.9720).

## E8 ablation (k=7, per-fold Jaccard)
SHAP-only 0.9674/0.825 · w/o Domain 0.9749/0.825 · w/o Cost 0.9749/0.825 · w/o Ψ 0.9721/0.747 · Full 0.9749/0.761.
→ Ψ now helps (+0.014 J, +0.003 F1). Domain/Cost terms no longer raise Jaccard (reverses the 15-feat narrative).

## E10 random-constant control (20 seeds)
REALISE J 0.761 vs random 0.795±0.063 (14/20 seeds ≥ REALISE); domain 0.786 vs 0.746.

## Honest reading
Strong: (1) TSF = clock leakage, missed in prior AWID3 work; (2) clean positional-leakage 2×2; (3) REALISE best chronological generalisation and highest repeated-CV F1 (not significant); (4) REALISE most stable at small k (3, 5) vs SHAP-only, with Holm-significant results.
Weak: REALISE is not the most stable method overall (MI/RF higher; SHAP higher at k=7; RFE higher ρ); domain/cost terms no longer act as stabilisers; E10 random constants match REALISE Jaccard.
