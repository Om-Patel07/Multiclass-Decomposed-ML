# Research log

Dated, append-only lab notebook. One entry per work session or experiment batch.
Facts only: every number must come from code run in this repo, with its source
(command, `run_id`, commit, or file). Interpretation goes in `findings.md`, not here.
Never edit an old entry; add a correction entry that refers to it.

Entry template:
```
## YYYY-MM-DD — <title> (<author>)
- Commit: <short hash>    Branch: <branch>
- What ran: <command / script>
- run_ids: <ids written to results/results.csv, or "none">
- Config: <non-default settings; link config.py values>
- Observations (facts + numbers, with source):
- Deviations from proposal: <none | what and why, also add to CLAUDE.md §9>
- Problems / surprises:
- Next:
```

---

## 2026-12-05 — Repo and data setup (Omkumar)
- Commit: 92da86e    Branch: omkumar/saturday-setup
- What ran: `python -m pytest -q tests` -> 13 passed (17.2 s).
- run_ids: none (no model runs yet).
- Real data loaded from UCI via `ucimlrepo` (ids 602, 42, 109). Checked with
  `src.data.load(name)` and `np.bincount(y)`:
  - Dry Bean: X 13611 x 16, K=7, largest/smallest class 3546/522 (ratio 6.8).
  - Glass: X 214 x 9, K=6, largest/smallest class 76/9 (ratio 8.4).
  - Wine: X 178 x 13, K=3, largest/smallest class 71/48 (ratio 1.5).
  - All three match proposal Table 1 exactly.
- Synthetic: `make_grid_cell("severe", "high", 0)` class counts = 1515 / 287 / 137 / 61
  (priors 75/15/7/3, labels sampled from Categorical(pi), N=2000).
- Deviations from proposal:
  - K-scaling set uses d = max(10, K-1): a regular simplex with K vertices needs
    K-1 dimensions, so d=10 cannot hold K=15 or K=20.
  - Provisional values the proposal does not fix: Delta_mu/sigma = 4 / 2 / 1
    (Low / Medium / High), seeds 0-4, N=2000 for the 2D and K-scaling sets.
- Next: experiment runner (Sun), LR models (Jasmit), SVM wrappers (Arya).

## 2026-12-06 — From-scratch LR models (Jasmit)
- Commit: 669aae7    Branch: Jasmit
- What ran: `python -m pytest -q tests/test_lr.py` -> 19 passed (4.4 s). `tests/test_data.py` UCI
  loader tests fail in the cloud sandbox only (UCI host blocked by its network proxy); others pass.
- run_ids: none (no runner yet; nothing written to results.csv).
- Code: `src/models/lr_binary.py` (binary L2 LR + shared GD solver), `src/models/lr_multiclass.py`
  (OvA, OvO with vote / norm_vote / coupling, Softmax). New constants in `src/config.py`:
  LR_TOL, LR_MAX_ITER, LAMBDA_GRID, LAMBDA_GRID_A2, COUPLING_TOL, COUPLING_MAX_ITER.
- Observations (Wine from `sklearn.datasets.load_wine`, standardized on all data, checks only):
  - Binary LR (class 0 vs rest) vs sklearn LogisticRegression(C = 1/(N lambda)): max coef diff
    1.3e-4 / 3.2e-4 / 2.6e-3 at lambda 1e-1 / 1e-2 / 1e-3 (146 / 496 / 2765 GD iterations, all converged).
  - Softmax vs sklearn multinomial at lambda 1e-2: max probability diff 9.4e-5 (2496 iterations).
    At lambda 1e-3 Softmax hits T = 5000 without converging (prob diff 7.2e-3).
  - 5-fold Macro-F1 at lambda 1e-2 (seed 0): Wine OvA 0.983, OvO-vote 0.988, OvO-coupling 0.983,
    Softmax 0.983; Iris OvA 0.926, OvO-vote 0.953, OvO-coupling 0.946, Softmax 0.960. Ad hoc script, not report-grade.
  - Iterations to converge on syn_balanced_low and syn_severe_high (seed 0, fold 0) over lambda in
    {0, 1e-4, ..., 1e2}: non-converged (T = 5000) were OvO at lambda 0 on balanced_low, and all three
    strategies at lambda 1e2 on both cells. Slow at large lambda because L includes lambda while the
    unpenalized bias has curvature <= 1/4, so the bias moves slowly with step 1/L.
- Deviations from proposal: none in formulas. Implementation choices logged in CLAUDE.md §9 (PROVISIONAL).
- Problems / surprises: non-convergence above; needs a team decision (see CLAUDE.md §9).
- Next: runner integration (Om), ablations A1 and A2 (Mon).

## 2026-12-06 — LR iteration cap raised to T = 30000 (Jasmit)
- Commit: f547bbc    Branch: Jasmit
- Decision: Jasmit approved raising T (proposal: 5000). Chosen value 30000 (`config.LR_MAX_ITER`).
- What ran: ad hoc convergence survey with max_iter = 200000 (seed 0, fold 0, standardized train split).
  - Iterations needed at lambda = 1e2: syn_balanced_low 5470 / 3251 / 3232 (OvA / OvO / Softmax),
    syn_balanced_high 5430 / 3318 / 3182, syn_severe_high 27255 / 22309 / 20985,
    syn_severe_low 26358 / 21582 / 20285.
  - Wine Softmax (all 178 points): lambda 1e-3 -> 21829; 1e-4 -> 140746; 0 -> not converged at 200000.
  - lambda = 0: syn_severe_low OvO not converged at 200000 (OvA 13554, Softmax 47917).
- Re-check at T = 30000: every strategy converged for every lambda in {0, 1e-4, ..., 1e2} on
  syn_balanced_low and syn_severe_high; Wine Softmax lambda 1e-3 converged (21829).
  `python -m pytest -q tests/test_lr.py` -> 19 passed.
- Still expected to hit T: lambda = 0 on (near-)separable data (no finite minimizer) and very small
  lambda (1e-4) on small real datasets. Reported with converged = False.
- Deviations from proposal: T = 30000 instead of 5000 (CLAUDE.md §9, report_outline Deviations).

## 2026-12-07 — Main comparison: 6 models x 12 datasets x 5 seeds (Omkumar, with Claude)
- Commit: 9d3929c    Branch: omkumar/saturday-setup (merged main + Arya first)
- What ran: `python -m experiments.run_main --jobs 10 --resume` (12-core machine), 6,278 s wall.
  Log: results/logs/run_main_9d3929c.log (not committed).
- run_ids: 20261207T232251Z-400090 (ablation = none, class_weight = none, default aggregations:
  OvA sum_norm, OvO coupling). 1,680 rows = 6 models x 280 (dataset, seed, fold) splits; no
  duplicate keys. LR test probabilities in results/proba/20261207T232251Z-400090/.
- Provenance correction: 1,679 rows were first written as `9d3929c-dirty`. Cause: results/results.csv
  is tracked, so the first append made the working tree dirty. `git diff 9d3929c -- src experiments`
  was empty after the run, so the code was exactly 9d3929c. A pandas script changed only the
  git_commit cell of those rows to `9d3929c` (checked: no other cell changed). Fix for future runs:
  git_commit() now ignores results/ and is read once per process.
- Observations (means over 5 seeds x folds, from results.csv filtered on the run_id above):
  - Macro-F1 range per dataset (min-max over 6 models): Dry Bean 0.933-0.945, Glass 0.563-0.657,
    Wine 0.971-0.985; syn low-overlap cells 0.895-0.945; syn_severe_high 0.214-0.295.
  - Linear SVM OvA and OvO scored Macro-F1 0.214 on syn_severe_high and Linear SVM OvA 0.278 on
    syn_moderate_high; LR strategies 0.282-0.377 on the same cells.
  - LR non-convergence at T = 30000: 55 of 840 LR rows (converged = False): Dry Bean 15/15 (all
    OvA, OvO, Softmax), Glass OvO 21, Glass Softmax 13, syn_severe_low OvO 4, Wine OvA 1, Wine OvO 1.
    Kept in the data and reported, not dropped.
  - Dry Bean LR jobs took up to 918 s each (7-lambda tuning on the 15% validation split + refit).
- Deviations from proposal: none new.
- Problems / surprises: the -dirty labelling above; save_proba wrote files on --dry-run (fixed with
  "dryrun-" run ids, make_run_id in experiments/common.py).
- Next: A1 (OvO aggregation) and A2 (lambda sweep) scripts added; run them, then A3, K-scaling,
  2D boundaries, tables and figures.

## 2026-12-07 — Ablation A1: OvO aggregation (Claude, for Omkumar)
- Commits: 04951f6 (first part), e507587 (resume; only --resume code added, model code unchanged).
- What ran: `python -m experiments.ablation_a1_ovo_agg --jobs 10`; stopped by Claude Code at
  172/280 splits because the system was low on memory. Resumed with
  `python -m experiments.ablation_a1_ovo_agg --resume --jobs 6` (108 splits).
- run_ids: 20261208T010906Z-0fca89 (516 rows), 20261208T020341Z-de0552 (324 rows). 840 rows total =
  280 splits x {vote, norm_vote, coupling}; no duplicate (dataset, seed, fold, aggregation).
- Check: A1 coupling ECE equals the main-run OvO-LR ECE (Dry Bean 0.017, Glass 0.182, Wine 0.116),
  as expected since both tune and fit OvO-LR the same way.
- Observations (results/tables/T4_A1_*.md, W_A1.md):
  - ECE, coupling vs norm_vote: Dry Bean 0.017 vs 0.646; Glass 0.182 vs 0.316; Wine 0.116 vs 0.315;
    syn_severe_low 0.024 vs 0.463. Exceptions where norm_vote is lower: syn_balanced_high
    0.050 vs 0.061, syn_moderate_high 0.052 vs 0.057.
  - Paired Wilcoxon over 280 splits (norm_vote - coupling): ECE median diff +0.187, p = 1.8e-37;
    log-loss median diff +0.679, p = 3.5e-47.
  - Macro-F1 nearly identical across aggregations (e.g. Dry Bean 0.941 all three; Glass coupling
    0.627 vs vote 0.620).
- Deviations from proposal: none.
- Next: A2 running (`--resume --jobs 6`, commit e507587); then A2 tables.

## 2026-12-08 — Ablation A2: lambda sweep (Claude, for Omkumar)
- Commits: a2fb2aa (first part), e581036 (rest). `git diff a2fb2aa e581036 -- src
  experiments/ablation_a2_lambda.py experiments/common.py` is empty, so model and A2 code are the same.
- What ran: `python -m experiments.ablation_a2_lambda --resume --jobs 6` (stopped by memory), then the
  unattended supervisor `python -m experiments.supervise --module experiments.ablation_a2_lambda
  --name a2 --ablation A2 --expected 6720 --jobs 4 3 2 --tables --commit`. Supervisor needed 1
  attempt (2,174 fits, 2026-12-07 21:40 to 22:18 local); results commit adafa07.
- run_ids: 20261208T022821Z-c51aba (4,546 rows, a2fb2aa), 20261208T024014Z-278e7f (2,174 rows,
  e581036). 6,720 rows = 280 splits x 3 LR strategies x 8 lambdas. No tuning; class_weight none.
- Observations (results/tables/T4_A2_*.md):
  - Grid Macro-F1 is flat for lambda <= 1e-3 (OvA 0.634-0.636, OvO and Softmax 0.643), then falls:
    lambda = 0.1 gives OvA 0.535, OvO 0.542, Softmax 0.566; lambda = 100 gives 0.179-0.184.
  - Grid ECE is lowest at lambda <= 1e-4 (OvA 0.050, OvO 0.042, Softmax 0.041-0.042) and rises to
    0.232-0.249 at lambda = 1. It drops again at lambda = 10 and 100 (0.017-0.107) while Macro-F1 is
    near chance: predictions shrink toward one class at high confidence matching its accuracy. Low ECE
    there does not mean a useful model.
  - Softmax ECE <= OvO <= OvA for every lambda in 1e-3..1 on the grid.
  - Real data: Dry Bean at lambda = 1: OvO 0.685, Softmax 0.506, OvA 0.401. Wine is best at
    lambda = 0.1 (0.983-0.986). Glass is best at lambda <= 1e-4 (OvO 0.633-0.634).
  - Non-converged fits (converged = False at T = 30000): 392 of 6,720. Mostly lambda <= 1e-4 on
    Glass, Wine, Dry Bean, syn_severe_low, syn_moderate_low (no finite minimizer or slow), Dry Bean at
    lambda <= 1e-3 for all strategies, Dry Bean OvO at 1e-2. Surprise: OvA at lambda = 100 did not
    converge on syn_severe_low (10 fits) and syn_severe_medium (5 fits); not yet explained.
    All kept in the data.
- Deviations from proposal: none.
- Next: A3 (needs --resume), K-scaling, 2D boundaries, figures, findings.md update.

## 2026-12-08 — A3, K-scaling, 2D boundaries, figures (unattended chain; Claude, for Omkumar)
- Code commit 22f8594: A3 rewritten to one job per (dataset, seed, fold, model, class_weight) with
  rows appended as jobs finish and --resume; scaling_k appends per (K, seed), has --resume, and sets
  OMP/OPENBLAS/MKL_NUM_THREADS=1 before NumPy import; tables/figures take every 1C row (newest per
  key) instead of only the newest run_id; F3 reads the main-comparison probabilities
  (run 20261207T232251Z-400090) instead of an A3 run. Smoke-tested with --quick (resume skipped all
  done rows on a clean commit).
- What ran: a chain script (session scratchpad, not in repo) calling, in order:
  `python -m experiments.supervise --module experiments.ablation_a3_class_weight --name a3
  --ablation A3 --expected 3360 --jobs 4 3 2 --tables --commit`;
  `python -m experiments.supervise --module experiments.scaling_k --name scaling --ablation none
  --track 1C_scaling --expected 210 --jobs 1 --tables --commit`;
  `python -m experiments.boundary_2d`; `python -m experiments.make_tables`;
  `python -m experiments.make_figures`; git commit. Every step passed on its first try.
- A3: run_id 20261208T130706Z-84057e, commit 22f8594, 3,360 rows (280 splits x 6 models x
  {none, balanced}), 08:07-11:58 local. Results commit f18e396.
  - Check: A3 class_weight = none rows reproduce the main run (e.g. Glass LR OvA Macro-F1 0.598,
    Glass OvO non-converged 21/25), as expected since both tune and fit the same way.
  - Macro-F1 (balanced vs none), examples: syn_severe_high Linear SVM OvA 0.346 vs 0.214, LR OvA
    0.353 vs 0.282, LR Softmax 0.330 vs 0.292; Glass LR OvA 0.662 vs 0.598, Softmax 0.676 vs 0.601.
    On low-overlap imbalanced cells balancing lowers Macro-F1 (syn_severe_low Softmax 0.857 vs 0.905).
  - Min per-class recall (balanced vs none): syn_severe_medium LR OvA 0.513 vs 0.127, OvO 0.567 vs
    0.188, Softmax 0.568 vs 0.192; Glass LR OvA 0.336 vs 0.047, Softmax 0.405 vs 0.083.
  - Wilcoxon (balanced - none, 280 pairs): min recall up for every model (median +0.035 to +0.098,
    all p < 1e-27). Macro-F1 up for LR OvA (median +0.005, p = 2.9e-10) and Linear SVM OvA (+0.008,
    p = 4.4e-15); no significant change for LR OvO (p = 0.88), LR Softmax (p = 0.77), RBF OvO
    (p = 0.13); Linear SVM OvO median 0, p = 0.021.
  - LR non-converged at T = 30000: 154 of 1,680 LR rows (Dry Bean all 30; Glass 88; syn_severe_low
    27; Wine 9). Kept.
- K-scaling (Track 1C): run_id 20261208T165841Z-c1ee00, commit f18e396 (code = 22f8594; f18e396
  only adds results), 210 rows (6 K x 5 seeds x 7 models, 3 repeats, median), 11:58-12:01. All LR
  fits converged. Results commit 3a98721.
  - Train time K = 3 -> 20 (s): LR OvA 0.0056 -> 0.156, LR OvO 0.0058 -> 0.788, Softmax 0.0095 ->
    0.154; RBF OvA 0.089 -> 0.526, RBF OvO 0.044 -> 0.354; Linear SVM OvA 0.014 -> 0.070, OvO
    0.009 -> 0.585.
  - Inference K = 3 -> 20 (s): RBF OvO 0.030 -> 0.777, RBF OvA 0.043 -> 0.268, LR OvO (coupling)
    0.055 -> 1.063; LR OvA and Softmax <= 0.0003 throughout.
  - Caveats: d = max(10, K-1) grows with K; timings are on a laptop with other load; std at K = 5 is
    large (e.g. Linear SVM OvA 0.044 ± 0.041).
- 2D boundaries (F2, illustration only): seed 0, outer fold 0, tuned by 5-fold CV on train.
  Medium: LR OvA lambda 1e-3, OvO/Softmax 0.1, Linear SVM C 0.1, RBF C 10 gamma_mult 0.1.
  High: LR all 0.1, Linear SVM OvA C 1e-3, OvO 1e-2, RBF C 0.1 gamma_mult 1. Output-only (no CSV rows).
- Figures (commit 5ce81ba): F2_boundaries_2d_{medium,high}, F3_reliability_<6 datasets>,
  F4_recall_vs_rho (+ per overlap), F5_{train,infer}_time_vs_K (+ per learner), A3 and A4 bars.
  Note: F3 panel ECE pools all test points of a dataset over seeds and folds, so it differs from the
  per-split mean ECE in T2/T3 (e.g. Glass OvA 0.049 pooled vs 0.165 mean).
- Deviations from proposal: none new (BLAS thread pinning only enforces the documented timing setup).
- Next: findings.md verdicts, CLAUDE.md §9/§10 updates, push + PR, slides, report.

## 2026-12-08 — H2 rho_k test (proposal contribution (ii)) (Claude, for Omkumar)
- Why: proposal §2 (ii) says we "test whether [rho_k] predicts the measured loss in minority-class
  recall"; until now only figure F4 showed it. Analysis only, no new model runs.
- Code: `experiments/rho_test.py` (called at the end of `experiments/make_tables.py`). Inputs: LR rows
  on the synthetic grid, ablation none (run 20261207T232251Z-400090, class_weight none) and A3
  class_weight balanced (run 20261208T130706Z-84057e). rho_k = (1 - pi_k)/pi_k from the generating
  priors. Unit: one class in one split, 9 cells x 25 splits x 4 classes = 900 points.
- Output: results/tables/H2_rho_gap.{md,tex,csv}, H2_rho_slope.{md,tex,csv}.
- Results, class_weight none:
  - Paired recall gap (Softmax - OvA) vs rho_k: Spearman r = 0.483 (p = 9.2e-54), slope +0.031 per
    log10(rho), mean gap +0.0105. Medium overlap r = 0.677, slope +0.054. OvO - OvA: r = 0.443
    (p = 1.5e-44), medium r = 0.662.
  - Recall vs log10(rho_k) slope: OvA -0.385 [-0.419, -0.350], OvO -0.357, Softmax -0.354 (all
    overlap levels). Medium overlap: OvA -0.444 [-0.462, -0.425] vs OvO -0.389, Softmax -0.390
    (CIs do not overlap). High overlap: -0.586 vs -0.572 / -0.573 (overlapping CIs).
- Results, class_weight balanced (A3):
  - Recall vs log10(rho_k) slope, medium overlap: OvA -0.093 [-0.109, -0.077], OvO -0.016,
    Softmax -0.016; high overlap: OvA -0.104, OvO -0.002, Softmax -0.000.
  - Mean gap (Softmax - OvA) falls from 0.0105 to 0.0042, but its Spearman r with rho_k rises to
    0.608 (p = 5.4e-92).
- Caveats: the 4 classes of one split are not independent (recalls share a confusion matrix), so
  the p-values are optimistic; rho_k takes only 7 distinct values (0.33 to 32.3); priors, not
  realized counts.
- Deviations from proposal: none (adds the test the proposal promised).

## 2026-12-08 — Branch renamed
- `omkumar/saturday-setup` renamed to `omkumar/experiments-and-results` (local and origin; old remote
  branch deleted; its PR #1 was already merged). Commit hashes are unchanged, so every git_commit in
  results.csv still resolves. Earlier log entries keep the old name as written.

## 2026-12-10 — Seed-level statistics and cluster-bootstrap rho test (Jasmit)
- Why: review of the final report pointed out that fold-level pairing (225 grid / 280 total pairs)
  and class-by-fold OLS intervals treat dependent observations as independent.
- Code: `src/eval/stats.py` (`unit="seed"` default: average folds within each seed, then pair),
  `experiments/rho_test.py` (fold-averaged per-class recall, cluster bootstrap over (cell, seed),
  B = 2000, rng seed 0, paired slope differences), `experiments/make_tables.py` (new
  T6_lr_convergence), `tests/test_svm_eval.py` (test covers both units). No new runs; results.csv
  unchanged. Regenerated with `python -m experiments.make_tables`.
- Results (seed level): grid Macro-F1 OvA - Softmax -0.0056 (p = 9.6e-8, n = 45), OvA - OvO -0.0048
  (p = 1.2e-6), OvO - Softmax p = 0.92, linear SVM OvA - OvO -0.0028 (p = 3.5e-4). Grid log-loss
  OvA - Softmax +0.0064 (p = 0.0012), OvO - Softmax +0.0025 (p = 3.8e-6); ECE +0.0041 (p = 0.012),
  +0.0032 (p = 0.0027); OvA vs OvO ECE p = 0.95. A1 votes - coupling ECE +0.191 (p = 4.5e-10,
  n = 60); A4 logits - sum ECE -0.0007 (p = 0.73); A3 min recall rises for all models (p <= 8.7e-8),
  Macro-F1 only for LR-OvA (+0.0040, p = 5.5e-4) and linear SVM OvA (+0.0023, p = 0.0023).
- rho test: medium overlap, unweighted: slopes OvA -0.444 [-0.489, -0.420], OvO -0.389, Softmax
  -0.390; paired OvA - Softmax -0.054 [-0.073, -0.043], OvA - OvO -0.055 [-0.073, -0.043]. High
  overlap difference -0.012 [-0.023, -0.007]. Spearman (descriptive) Softmax - OvA gap vs rho:
  0.71 overall, 0.91 at medium overlap.
- Change vs earlier tables: fold-level "non-overlapping CI" claim dropped; the per-strategy CIs now
  overlap slightly at medium overlap, but the paired difference excludes 0.
