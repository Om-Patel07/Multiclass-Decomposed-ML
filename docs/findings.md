# Findings

Claims for the report and presentation. Each claim must cite evidence that can be
regenerated: `run_id`s / a filter on `results/results.csv`, a figure in `figures/`,
and the commit. No claim without evidence. Negative and null results count: record them.

Status: `pending` (no data yet) · `supported` · `refuted` · `mixed` · `inconclusive`.

## Hypothesis scoreboard

| ID | Claim (proposal §2) | Status | Evidence | Report section |
|---|---|---|---|---|
| H1 | Softmax-LR has lower log-loss and ECE than OvA-LR and OvO-LR (heuristic normalization); gap widens with overlap; coupling closes most of OvO's gap | pending | | Results: calibration |
| H2 | Under growing imbalance, OvA minority recall and Macro-F1 drop faster than OvO and Softmax, in proportion to rho_k; class weighting reduces the gap | pending | | Results: imbalance |
| H3 | Linear LR: OvA and OvO training cost ~linear in K. RBF-SVM: OvO cheaper to train than OvA; OvO inference ~quadratic in K | pending | | Results: cost |

## Ablations

| ID | Question | Status | Evidence | Report section |
|---|---|---|---|---|
| A1 | Does coupling recover calibrated probabilities from OvO? | pending | | Ablations |
| A2 | Sensitivity of accuracy and ECE to lambda; is any ranking a tuning artifact? | pending | | Ablations |
| A3 | How much of OvA's imbalance penalty does reweighting remove? | pending | | Ablations |
| A4 | Which OvA normalization calibrates best? | pending | | Ablations |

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
- [ ] Every LR run converged (`converged` column) or non-convergence is reported.
