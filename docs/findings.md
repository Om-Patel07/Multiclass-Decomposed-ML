# Findings

Claims for the report and presentation. Each claim must cite evidence that can be
regenerated: `run_id`s / a filter on `results/results.csv`, a figure in `figures/`,
and the commit. No claim without evidence. Negative and null results count: record them.

Status: `pending` (no data yet) · `supported` · `refuted` · `mixed` · `inconclusive`.

## Hypothesis scoreboard

| ID | Claim (proposal §2) | Status | Evidence | Report section |
|---|---|---|---|---|
| H1 | Softmax-LR has lower log-loss and ECE than OvA-LR and OvO-LR (heuristic normalization); gap widens with overlap; coupling closes most of OvO's gap | mixed | Grid Wilcoxon (225 pairs, run 400090, W_grid_lr_strategies): Softmax lower log-loss than OvA (median diff 0.0055, p = 1.6e-10) and OvO (0.0026, p = 2.0e-12); lower ECE than OvA (0.0060, p = 0.0016) and OvO (0.0041, p = 4.1e-6). Differences are small. Gap does NOT widen with overlap: at high overlap ECE is 0.071 / 0.061 / 0.064 (balanced; OvA / OvO / Softmax), the largest spread is at low overlap (T2_grid_ece). Real data (T3_real_ece) does not follow it: Softmax ECE is the highest on Glass (0.200) and Wine (0.169). Coupling part supported by A1 (see below). | Results: calibration |
| H2 | Under growing imbalance, OvA minority recall and Macro-F1 drop faster than OvO and Softmax, in proportion to rho_k; class weighting reduces the gap | mostly supported | Supported at medium overlap: rarest-class recall LR OvA / OvO / Softmax = 0.364 / 0.422 / 0.432 (moderate) and 0.135 / 0.193 / 0.198 (severe) (T2_grid_minority_recall); grid Macro-F1 OvA < Softmax (median -0.0035, p = 3.9e-14) and OvA < OvO (p = 1.8e-12). At high overlap all strategies are near 0 recall, at low overlap gaps are small. Weighting raises min recall for every model (A3 Wilcoxon, all p < 1e-27) and Macro-F1 only for OvA models (LR OvA p = 2.9e-10, Linear SVM OvA p = 4.4e-15), but OvA stays below OvO/Softmax after weighting (severe_medium min recall 0.513 vs 0.567 / 0.568). "In proportion to rho_k": supported (H2_rho_gap, H2_rho_slope): the paired per-class recall gap Softmax - OvA grows with rho_k (Spearman r = 0.48, p = 9e-54; medium overlap r = 0.68); OvA's recall falls faster with log10(rho_k) at medium overlap (slope -0.44 vs -0.39, CIs disjoint). With balanced weights OvO/Softmax recall no longer depends on rho_k (slope ~ -0.01) but OvA's still does (-0.09 to -0.10): weighting shrinks the mean gap (0.0105 -> 0.0042) but does not remove OvA's rho_k dependence. Caveat: classes within a split are not independent, p-values optimistic. | Results: imbalance |
| H3 | Linear LR: OvA and OvO training cost ~linear in K. RBF-SVM: OvO cheaper to train than OvA; OvO inference ~quadratic in K | mixed | Run c1ee00 (T5_scaling_*, F5). RBF OvO trains faster than RBF OvA at every K (K = 20: 0.354 s vs 0.526 s): supported. RBF OvO inference grows faster than OvA (0.030 -> 0.777 s, x26 for K 3 -> 20, K(K-1)/2 grows x63; OvA 0.043 -> 0.268 s): superlinear, not clearly quadratic. Linear LR training is not linear in K: OvA x28, OvO x136 for K x6.7 (d also grows with K; per-fit iterations vary). | Results: cost |

## Ablations

| ID | Question | Status | Evidence | Report section |
|---|---|---|---|---|
| A1 | Does coupling recover calibrated probabilities from OvO? | supported | Runs 0fca89 + de0552 (W_A1): norm_vote - coupling ECE median +0.187 (p = 1.8e-37), log-loss +0.679 (p = 3.5e-47); Dry Bean ECE 0.017 vs 0.646. Macro-F1 unchanged. Exceptions: syn_balanced_high, syn_moderate_high (norm_vote slightly lower ECE). | Ablations |
| A2 | Sensitivity of accuracy and ECE to lambda; is any ranking a tuning artifact? | supported (ranking not a tuning artifact) | Runs c51aba + 278e7f (T4_A2_*): grid Macro-F1 flat for lambda <= 1e-3, OvA lowest at every lambda; grid ECE Softmax <= OvO <= OvA for every lambda in 1e-3..1. Low ECE at lambda >= 10 comes with near-chance Macro-F1 (degenerate). 392/6,720 fits non-converged, mostly lambda <= 1e-4. | Ablations |
| A3 | How much of OvA's imbalance penalty does reweighting remove? | mixed | Run 84057e (T4_A3_*, W_A3, F4): weighting raises OvA min recall strongly (syn_severe_medium LR OvA 0.127 -> 0.513, Glass 0.047 -> 0.336) and OvA Macro-F1 a little; it raises OvO/Softmax recall as much, so the OvA gap remains. On low-overlap imbalanced cells weighting lowers Macro-F1 (syn_severe_low Softmax 0.905 -> 0.857). | Ablations |
| A4 | Which OvA normalization calibrates best? | inconclusive | A4 rows (W_A4_ece): softmax_logits - sum_norm ECE median +0.006, p = 0.26 (280 pairs). Dataset-dependent: softmax_logits better on Dry Bean (0.023 vs 0.049), sum_norm better on Glass (0.165 vs 0.201). | Ablations |

## Other findings

Template:
```
### F<n>: <one-line claim>
- Status: ...
- Evidence: results.csv filter `<...>` (run_ids ...), figure `figures/...`, commit ...
- Numbers: mean ± std over 5 seeds; Wilcoxon p = ...
- Caveats:
- Report use: section / table / figure id
```

## Sanity checks (verify before trusting results)

- [x] From-scratch binary LR matches sklearn `LogisticRegression` (same lambda mapping) on Wine.
      (Dec 6: max coef diff < 1e-3 at lambda 1e-1, 1e-2, with and without balanced weights; `tests/test_lr.py`.)
- [x] Softmax / OvA / OvO from scratch reach sensible accuracy on Iris or Wine.
      (Dec 6: mean 5-fold accuracy > 0.95 on Wine for every strategy; `tests/test_lr.py`.)
- [x] Pairwise coupling output sums to 1 and agrees with voting argmax on easy data.
      (Dec 6: recovers consistent p within 1e-4; agrees with voting on > 99% of syn_balanced_low; `tests/test_lr.py`.)
- [ ] ECE implementation checked on a hand-made example.
- [x] Every LR run converged (`converged` column) or non-convergence is reported.
      (Dec 8: counts per run in docs/research_log.md: main 55/840, A2 392/6,720, A3 154/1,680, 1C 0.)
