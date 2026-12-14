# Report draft log (input for the final report, Dec 10–11)

Purpose: everything needed to write the 12–14 page report without re-reading code or logs.
For each section: what to say, the numbers to use (with their source), the table/figure to show,
and caveats. Interpretation here is a draft; facts come from `docs/research_log.md` and
`results/results.csv`. Hypothesis verdicts live in `docs/findings.md`.

Rules when turning this into the report:
- Every number must come from a table in `results/tables/` or a figure in `figures/`. Do not retype
  a number from memory; copy it from the table file named next to it.
- Means are over 5 seeds x outer folds (Dry Bean: 5 seeds x one 70/15/15 split). Report mean ± std.
- Calibration metrics (log-loss, ECE) are for LR models only. SVMs get classification metrics and
  timing only (proposal §3.7).
- State the ECE convention once: tables give the mean of per-split ECE (15 equal-width bins);
  reliability diagrams (F3) pool all test points of a dataset, so their panel ECE is different.

## 0. Status snapshot (Dec 8)

All experiments in the proposal have been run from clean commits on branch
`omkumar/experiments-and-results` (renamed from `omkumar/saturday-setup` on Dec 8).

| Experiment | run_id(s) | Rows | Code commit |
|---|---|---|---|
| Main comparison (6 models x 9 grid cells + 3 real datasets) | 20261207T232251Z-400090 | 1,680 | 9d3929c |
| A1 OvO aggregation | 20261208T010906Z-0fca89, 20261208T020341Z-de0552 | 840 | 04951f6 / e507587 |
| A2 lambda sweep | 20261208T022821Z-c51aba, 20261208T024014Z-278e7f | 6,720 | a2fb2aa / e581036 |
| A3 class weighting | 20261208T130706Z-84057e | 3,360 | 22f8594 |
| A4 OvA normalization (Arya) | 20261206T215032Z-9f21bc | 840 | be56dd5 |
| Track 1C K-scaling | 20261208T165841Z-c1ee00 | 210 | f18e396 (code = 22f8594) |
| F2 2D boundaries | figure only | — | 9fdf80c tree |

Still open: team OK on PROVISIONAL values (CLAUDE.md §9), equations for slides, presentation (Dec 9).

## 1. Introduction (≈1 page)

- Question: does the choice of multiclass strategy (OvA, OvO, direct Softmax) matter, and when, for
  LR and SVMs, as class imbalance and feature overlap grow? Three axes: accuracy (Macro-F1, balanced
  accuracy, minority recall), probability calibration (log-loss, ECE), and cost (time vs K).
- Controlled study: base learner, loss, regularizer, optimizer and tuning budget held fixed; only
  the strategy changes. OvA vs OvO is compared within the same learner (LR or linear SVM).
- Contributions to list: (1) a from-scratch NumPy LR family with one shared optimizer; (2) a
  synthetic 3x3 imbalance x overlap grid with controlled Bayes error; (3) four ablations; (4) a
  paired statistical comparison across 280 splits.
- One-paragraph preview of results (see §6–9 below): differences between strategies are small when
  classes are balanced or well separated, and appear under imbalance + medium overlap; coupling is
  essential for OvO probabilities; Softmax's calibration edge is small and does not hold on all real data.

## 2. Related work (≈0.5–1 page)

Proposal references 1–8 (CLAUDE.md "References"). Talking points:
- Rifkin & Klautau 2004: well-tuned OvA is as accurate as other schemes. Our Macro-F1 results on
  balanced cells agree (all models within 0.004 on syn_balanced_*).
- Hsu & Lin 2002: OvO is cheaper to train for kernel SVMs. Our Track 1C agrees (§8).
- Hastie & Tibshirani 1998; Wu, Lin & Weng 2004: pairwise coupling. Our A1 shows how much it matters.
- Zadrozny & Elkan 2002; Guo et al. 2017: calibration and ECE.
- Böhning 1992: Lipschitz bound used for the Softmax step size.

## 3. Method: LR family (Jasmit; ≈2 pages)

Source: CLAUDE.md §3, `src/models/lr_binary.py`, `src/models/lr_multiclass.py`.
- Binary L2 LR, bias unpenalized, loss averaged over N; gradient; Lipschitz bound
  L ≤ (c_max / 4N)||X||² + λ; step 1/L; zero init; stop at ||grad|| < 1e-5 or T = 30,000.
- OvA: K problems; decomposition-induced imbalance ρ_k = (1 − π_k)/π_k (≈32 for the rarest class
  in Severe). Probabilities: sum-normalized (default), softmax of logits (A4), raw (argmax only).
- OvO: K(K−1)/2 problems on pair data; majority vote (ties by summed r_ij); normalized votes
  2v_i/(K(K−1)); pairwise coupling fixed point with n_ij = N_i + N_j, tolerance 1e-6.
- Softmax: multinomial loss, log-sum-exp; Böhning bound L ≤ (c_max/2N)||X||² + λ.
- Class weights: balanced c_i = N/(K N_{y_i}) for Softmax, N'/(2N'_{y_i}) inside binary problems.
- Implementation choices not fixed by the proposal (CLAUDE.md §9, Dec 6): per-sub-problem loss
  averaging; cyclic coupling scheme from uniform p with a 1,000-sweep cap.
- Verification (findings.md "Sanity checks"): binary LR matches sklearn within 1e-3 on Wine;
  Softmax matches sklearn multinomial; every strategy > 0.95 accuracy on Wine; `pytest tests`.

## 4. Method: SVM benchmarks and controls (Arya; ≈0.5 page)

Source: proposal §3.7–3.8, `src/models/svm.py`, `src/config.py`.
- Exactly three: Linear SVM OvA, Linear SVM OvO, RBF-SVM OvO (scikit-learn). RBF-SVM OvA appears
  only in the timing study (to test H3).
- Grids (PROVISIONAL, CLAUDE.md §9): linear C ∈ {1e-3..1e3} (7 values, same count as LR's λ grid);
  RBF C ∈ {0.1, 1, 10, 100} x γ = mult/d, mult ∈ {0.1, 1, 10} (12 configs). Note the RBF budget is
  larger than LR's; say so.
- Controls: same learner for OvA vs OvO; 2D plots are illustration only.

## 5. Experimental setup (Omkumar; ≈1.5 pages)

Source: CLAUDE.md §4–7, `src/config.py`, `src/data/*`, research_log 2026-12-05.
- Synthetic GMM: means on a regular simplex with pairwise distance Δμ, σ = 1. Overlap Δμ/σ =
  4 / 2 / 1 (low / medium / high; pairwise Bayes error ≈ 2.3% / 16% / 31%). PROVISIONAL.
  Imbalance (K = 4): balanced 25:25:25:25, moderate 50:25:15:10, severe 75:15:7:3. N = 2,000,
  d = 10, labels sampled y ~ Categorical(π).
- 2D set: K = 3, d = 2, N = 2,000. K-scaling: K ∈ {3,5,7,10,15,20}, balanced, medium overlap,
  N = 2,000, d = max(10, K−1) (deviation: a K-simplex needs K−1 dims).
- Real data (UCI via `ucimlrepo`): Dry Bean (602; K 7, N 13,611, D 16), Glass (42; K 6, N 214, D 9),
  Wine (109; K 3, N 178, D 13). Shapes and class extremes match proposal Table 1.
- Splits: synthetic and Glass/Wine stratified 5-fold outer CV; tuning by inner stratified CV
  (3-fold for Glass/Wine) on the outer-train part only; Dry Bean 70/15/15. Standardization fitted
  on training data only.
- Tuning: λ ∈ {1e-4..1e2}, score Macro-F1 (PROVISIONAL). Seeds 0–4.
- Metrics: Macro-F1, balanced accuracy, per-class recall; LR: log-loss, ECE (M = 15); time.
  Paired Wilcoxon signed-rank over (seed, fold, cell) pairs: 225 pairs on the grid, 280 over all
  datasets.
- Table T1 (datasets): from §4 of CLAUDE.md.

## 6. Results: imbalance x overlap grid (H1, H2; ≈2 pages)

Tables: `T2_grid_macro_f1`, `T2_grid_balanced_acc`, `T2_grid_minority_recall`, `T2_grid_ece`,
`T2_grid_log_loss`, `W_grid_lr_strategies`, `W_grid_linear_svm`. Figure: F4 `F4_recall_vs_rho*`.

Accuracy (T2_grid_macro_f1):
- Balanced cells and low-overlap cells: all six models within ~0.01 (e.g. syn_balanced_low
  0.943–0.945). Strategy does not matter there.
- Imbalance + medium/high overlap is where models separate: syn_severe_medium LR OvO 0.570,
  Softmax 0.568, LR OvA 0.539, RBF OvO 0.528, Linear SVM OvO 0.523, Linear SVM OvA 0.456.
  syn_severe_high: Linear SVMs collapse to 0.214 (majority class only); LR 0.282–0.295.
- Paired tests (225 pairs): LR OvA < Softmax (median −0.0035, p = 3.9e-14); LR OvA < OvO
  (−0.0048, p = 1.8e-12); OvO vs Softmax no difference (p = 0.90). Linear SVM OvA < OvO
  (−0.0029, p = 4.6e-10).

Minority recall (H2; T2_grid_minority_recall, rarest class K−1):
- Moderate/medium: LR OvA 0.364, OvO 0.422, Softmax 0.432. Severe/medium: 0.135, 0.193, 0.198.
  Linear SVM OvA 0.009 on severe/medium.
- High overlap: all near 0 (severe/high ≤ 0.022). Low overlap: gaps small.
- ρ_k test (contribution (ii); tables `H2_rho_gap`, `H2_rho_slope`; script `experiments/rho_test.py`):
  per class and split (900 points), the paired recall gap Softmax − OvA grows with ρ_k
  (Spearman r = 0.48, p = 9e-54; medium overlap r = 0.68; slope +0.054 per decade of ρ). OvA's
  recall falls faster with log10 ρ_k at medium overlap (−0.44 vs −0.39 for OvO and Softmax, 95% CIs
  disjoint); at high overlap all three fall alike. So ρ_k does predict where OvA loses recall.
- With balanced class weights (A3 rows): OvO and Softmax recall no longer depends on ρ_k
  (slope ≈ −0.01 to −0.02), OvA's still does (−0.09 medium, −0.10 high). Weighting shrinks the mean
  gap (0.0105 → 0.0042) but OvA keeps a ρ_k-shaped penalty. Strong slide/report point.
- Caveat to state: the 4 classes in one split share a confusion matrix, so the points are not
  independent and p-values are optimistic; effect sizes and CIs are the safer evidence.
- Verdict H2: mostly supported. Holds at medium overlap and in the ρ_k test; at high overlap every
  strategy fails the rare class, at low overlap gaps are small; weighting does not close OvA's gap.

Calibration (H1; T2_grid_ece, T2_grid_log_loss, W_grid_lr_strategies):
- Softmax lower log-loss than OvA (median 0.0055, p = 1.6e-10) and OvO (0.0026, p = 2.0e-12);
  lower ECE than OvA (0.0060, p = 0.0016) and OvO (0.0041, p = 4.1e-6). OvA vs OvO ECE: p = 0.60.
- Effect sizes are small (third decimal).
- Gap does not widen with overlap: high-overlap ECE is 0.071 / 0.061 / 0.064 (balanced, OvA / OvO /
  Softmax). The largest ECE values and spread are at LOW overlap (balanced/low 0.170 / 0.252 / 0.210).
  Open question for the discussion: likely the Macro-F1-tuned λ gives under-/over-confident
  probabilities when classes are nearly separable. Not tested; label as a hypothesis.
- Verdict H1: mixed (direction supported, size small, overlap trend refuted).

## 7. Results: real datasets (≈1 page)

Tables: `T3_real_macro_f1`, `T3_real_balanced_acc`, `T3_real_log_loss`, `T3_real_ece`.
Figures: `F3_reliability_dry_bean`, `F3_reliability_glass`, `F3_reliability_wine`.

- Macro-F1: Dry Bean 0.933 (LR OvA) – 0.945 (RBF OvO); Wine 0.971 – 0.985 (Softmax best); Glass
  0.563 (Linear SVM OvA) – 0.657 (RBF OvO). Glass, the most imbalanced (76/9), shows the largest
  spread, with OvO > OvA for both linear learners (Linear SVM 0.648 vs 0.563; LR 0.627 vs 0.598).
- ECE: Dry Bean OvA 0.049, OvO 0.017, Softmax 0.017. Glass 0.165 / 0.182 / 0.200. Wine 0.148 /
  0.116 / 0.169. Log-loss: OvO (coupling) lowest on all three (Dry Bean 0.199, Glass 0.991, Wine 0.153).
- So on real data Softmax is not the best-calibrated; OvO with coupling is. This contradicts the
  first part of H1 for real data. Small N on Glass/Wine (≈36–43 test points per fold) makes ECE noisy.
- LR non-convergence on real data (kept, flagged): Dry Bean 15/15 LR fits at T = 30,000; Glass OvO
  21, Softmax 13; Wine 2. Say this in the text; results are still the iterate at T.

## 8. Results: cost vs K (H3; ≈1 page)

Tables: `T5_scaling_train_time_s`, `T5_scaling_infer_time_s`. Figures: `F5_train_time_vs_K`,
`F5_infer_time_vs_K`, `F5_train_time_vs_K_{lr,linear_svm,rbf_svm}`.
Fixed hyperparameters (PROVISIONAL): λ = 1e-2, C = 1, γ mult = 1; median of 3 repeats; single
BLAS thread.

- RBF-SVM: OvO trains faster than OvA at every K (K = 3: 0.044 vs 0.089 s; K = 20: 0.354 vs
  0.526 s). Supported, matches the cost model K(K−1)/2 · (2N/K)^α vs K · N^α.
- RBF OvO inference 0.030 → 0.777 s for K 3 → 20 (x26; pairs grow x63); OvA 0.043 → 0.268 s.
  Superlinear but not clearly quadratic. Likely reason (for discussion): libsvm evaluates kernel
  values against the shared support vectors once, so cost does not scale with the pair count alone.
- Linear LR training: OvA 0.0056 → 0.156 s (x28), OvO 0.0058 → 0.788 s (x136), Softmax 0.0095 →
  0.154 s for K x6.7. Not linear in K. Confounders: d = max(10, K−1) grows with K; gradient-descent
  iteration count depends on each sub-problem's conditioning.
- OvO-LR inference is the slowest at large K (1.06 s at K = 20) because coupling is an iterative
  per-sample fixed point. Worth a sentence: calibration from coupling has a runtime price.
- Caveats: laptop timings, other load present; K = 5 has large std (e.g. Linear SVM OvA 0.044 ± 0.041).
- Verdict H3: mixed.

## 9. Ablations (≈2 pages)

A1 OvO aggregation (Tables `T4_A1_*`, `W_A1`):
- Same fitted pairwise models, only aggregation changes. ECE coupling vs normalized votes: Dry Bean
  0.017 vs 0.646, Glass 0.182 vs 0.316, Wine 0.116 vs 0.315, syn_severe_low 0.024 vs 0.463.
  Wilcoxon (280 pairs, norm_vote − coupling): ECE +0.187, p = 1.8e-37; log-loss +0.679, p = 3.5e-47.
- Macro-F1 nearly identical (labels the same up to ties). Exceptions where votes are slightly better
  calibrated: syn_balanced_high, syn_moderate_high. Verdict: supported. Coupling is necessary.

A2 λ sweep (Tables `T4_A2_*`, `T4_A2_converged_share`):
- Grid Macro-F1 flat for λ ≤ 1e-3, then drops (λ = 0.1: 0.535–0.566; λ = 100: ≈0.18).
- LR OvA has the lowest grid Macro-F1 at every λ; ECE order Softmax ≤ OvO ≤ OvA at every λ in
  1e-3..1. So the strategy ranking is not an artifact of tuning.
- Low ECE at λ ≥ 10 comes with near-chance Macro-F1: a degenerate model can look calibrated.
  Good example for the discussion of ECE's limits.
- Dry Bean at λ = 1: OvO 0.685 vs Softmax 0.506 vs OvA 0.401 (OvO more robust to over-regularization).
- Convergence: 392 / 6,720 fits stop at T, mostly λ ≤ 1e-4 (no finite minimizer on separable data).
  Unexplained: OvA at λ = 100 on syn_severe_low (10) and syn_severe_medium (5).

A3 class weighting (Tables `T4_A3_*`, `W_A3_balanced_vs_none`; figures `A3_*`, `F4_recall_vs_rho*`):
- Min per-class recall rises for every model (median +0.035 to +0.098, all p < 1e-27). Examples:
  syn_severe_medium LR OvA 0.127 → 0.513, OvO 0.188 → 0.567, Softmax 0.192 → 0.568; Glass LR OvA
  0.047 → 0.336.
- Macro-F1 rises only for OvA models (LR OvA +0.005, p = 2.9e-10; Linear SVM OvA +0.008,
  p = 4.4e-15); no change for LR OvO (p = 0.88), Softmax (p = 0.77), RBF OvO (p = 0.13).
- Weighting does not close the OvA gap: after weighting OvA still trails (severe_medium min recall
  0.513 vs 0.567 / 0.568). On low-overlap imbalanced cells weighting lowers Macro-F1
  (syn_severe_low Softmax 0.905 → 0.857): trade-off between minority recall and overall F1.
- Verdict: mixed.

A4 OvA normalization (Tables `T4_A4_*`, `W_A4_ece`; figures `A4_ece`, `A4_log_loss`):
- softmax of logits vs sum-normalized ECE: median diff +0.006, p = 0.26 (no significant
  difference). Dataset-dependent: softmax_logits better on Dry Bean (0.023 vs 0.049), sum_norm better
  on Glass (0.165 vs 0.201). Verdict: inconclusive. Keep sum_norm as default (proposal).

## 10. Discussion, limitations, deviations (≈1.5 pages)

Main message draft: "Decomposition matters little when classes are balanced or well separated.
It matters under imbalance with moderate overlap, where OvA loses minority recall and Macro-F1.
For probabilities, the aggregation rule matters more than the decomposition: OvO with coupling is
as well calibrated as Softmax, and normalized votes are badly calibrated."

Limitations to state:
- One N (2,000) and one d (10) on the grid; overlap levels are provisional choices.
- Small real datasets (Glass 214, Wine 178): wide std, noisy ECE.
- Dry Bean has a single split per seed (70/15/15), so 5 pairs only.
- LR non-convergence at T = 30,000 on some fits (reported counts above).
- Timing on a shared laptop; d grows with K in the scaling set.
- Tuning by Macro-F1 may not give the best-calibrated λ (link to the low-overlap ECE observation).
- RBF-SVM has a larger tuning budget (12 configs) than LR (7).

Deviations from the proposal (copy from `docs/report_outline.md` "Deviations"):
- T = 30,000 instead of 5,000 (Dec 6, approved).
- d = max(10, K−1) in the scaling set.
- RBF-SVM OvA added for timing only.
- Implementation choices in CLAUDE.md §9 (loss averaging per sub-problem, coupling scheme and cap).
- Provisional values: overlap ratios, N for 2D/scaling sets, seeds, SVM grids, tuning score, 1C
  fixed hyperparameters (needs team sign-off before submission).

## 11. Conclusion (≈0.5 page)

- Practical advice: under imbalance, prefer OvO (with coupling) or Softmax over OvA for LR; use class
  weighting when minority recall matters, but expect lower Macro-F1 on easy data; never use vote
  counts as probabilities; for kernel SVMs OvO is cheaper to train.
- Future work: calibration-aware tuning (log-loss as tuning score), larger K on real data,
  post-hoc calibration (temperature scaling) on top of each strategy.

## A. Appendix: reproducibility

```
pip install -r requirements.txt
python -m pytest tests
python -m experiments.run_main --jobs 4 --resume
python -m experiments.ablation_a1_ovo_agg --jobs 4 --resume
python -m experiments.ablation_a2_lambda --jobs 4 --resume
python -m experiments.ablation_a3_class_weight --jobs 4 --resume
python -m experiments.ablation_a4_ova_norm --jobs 4
python -m experiments.scaling_k --resume
python -m experiments.boundary_2d
python -m experiments.make_tables
python -m experiments.make_figures
```
- Unattended: `python -m experiments.supervise --module <module> --name <n> --ablation <A..>
  --expected <rows> --jobs 4 3 2 --tables --commit` (restarts after crashes with fewer workers).
- Every row in `results/results.csv` has `run_id` and `git_commit`; rows from `-dirty` commits are
  excluded from tables. LR test probabilities: `results/proba/<run_id>/` (gitignored, regenerate).
- Machine used: Windows 11 laptop, 12 cores, 7.7 GB RAM. Wall time (from row timestamps): main ≈ 1 h 45 min,
  A1 ≈ 1 h 20 min incl. restart, A2 last 2,174 fits 38 min, A3 3 h 51 min, scaling 3 min.

## Figure and table checklist for the report

| Report item | File | Section |
|---|---|---|
| Table 1 datasets | CLAUDE.md §4 | 5 |
| Table 2 grid Macro-F1 + minority recall | results/tables/T2_grid_macro_f1, T2_grid_minority_recall | 6 |
| Table 3 grid LR calibration | results/tables/T2_grid_ece, T2_grid_log_loss | 6 |
| Table 4 real data | results/tables/T3_real_* | 7 |
| Table 5 Wilcoxon summary | results/tables/W_* | 6, 9 |
| Table 6 timing | results/tables/T5_scaling_* | 8 |
| Table 7 ablations | results/tables/T4_A1_ece, T4_A2_grid_*, T4_A3_min_recall, T4_A4_ece | 9 |
| Fig 1 pipeline | proposal Figure 1 | 1 or 5 |
| Fig 2 2D boundaries | figures/F2_boundaries_2d_high.png (medium as backup) | 6 |
| Fig 3 reliability | figures/F3_reliability_{dry_bean,glass,syn_severe_high}.png | 6, 7 |
| Fig 4 recall vs ρ_k | figures/F4_recall_vs_rho_medium.png | 6, 9 |
| Fig 5 time vs K | figures/F5_train_time_vs_K.png, F5_infer_time_vs_K.png | 8 |
| Fig 6 A3 bars | figures/A3_min_recall_lr_ova.png | 9 |
| Table 8 ρ_k test | results/tables/H2_rho_gap, H2_rho_slope | 6 |
