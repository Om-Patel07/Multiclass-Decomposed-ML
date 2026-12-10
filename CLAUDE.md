# CLAUDE.md — Multiclass Decomposition Study (COMP 5116, Fall 2026)

Source of truth: `COMP5116 Proposal (Revised).pdf` (repo root). This file condenses it for tracking.
If this file and the PDF disagree, the PDF wins, except for owner assignments (see "Task tracker").
Do not add models, datasets, metrics, or experiments that are not listed here. Proposed changes go
to "Open questions / decisions log" first and need team agreement.

## 1. Project in one paragraph

Title: *When Does Multiclass Decomposition Matter? An Empirical Study of Logistic Regression and
SVMs Under Class Imbalance and Feature Overlap.* Team: Jasmit Parekh, Omkumar Patel, Arya Patel.
Instructor: Prof. Yuhong Guo.

Central question: how do multiclass strategies (OvA, OvO, direct Softmax) and base learners (LR vs
SVM) affect predictive performance, probability calibration, and computational scaling as class
imbalance and feature overlap increase?

Core principle: **controlled study**. Base learner, loss, regularizer, optimizer, and tuning budget
are held fixed. Only the multiclass strategy changes. Never compare e.g. OvA-LR against OvO-SVM as a
strategy comparison.

## 2. Hypotheses (what the results must address)

- **H1 (calibration):** Softmax-LR has lower log-loss and ECE than OvA-LR and OvO-LR with heuristic
  normalization. Gap widens as overlap increases. Pairwise coupling closes most of OvO's gap.
- **H2 (imbalance):** As imbalance grows, OvA minority-class recall and Macro-F1 degrade faster than
  OvO and Softmax, in proportion to rho_k. Class weighting reduces the gap.
- **H3 (cost):** Linear LR: OvA and OvO training cost both roughly linear in K. RBF-SVM: OvO cheaper
  to train than OvA; OvO inference cost grows quadratically in K.

## 3. Math spec (implement exactly this)

### 3.1 Setup
- Augment inputs: `x_i <- [1, x_i]`, so bias is in `w`. **Bias excluded from L2 penalty.**
- `N_k` = training points in class k; prior `pi_k = N_k / N`.
- Per-example weights `c_i`: unweighted `c_i = 1`; balanced multiclass `c_i = N / (K * N_{y_i})`;
  balanced inside a binary sub-problem `c_i = N' / (2 * N'_{y_i})` with `N'` points in that sub-problem.
- Losses averaged over N (so one lambda grid works across datasets).

### 3.2 Binary L2 LR (base learner for OvA-LR, OvO-LR)
- `L_bin(w) = -(1/N) sum c_i [y_i log s(w^T x_i) + (1-y_i) log(1 - s(w^T x_i))] + (lambda/2) ||w||^2`
- `grad = (1/N) sum c_i (s(w^T x_i) - y_i) x_i + lambda w`
- Lipschitz bound: `L <= (c_max / (4N)) ||X||_2^2 + lambda` (spectral norm).

### 3.3 OvA-LR
- K classifiers, target `y_i^(k) = 1[y_i = C_k]`, all N points. Predict `argmax_k w_k^T x`.
- Decomposition-induced imbalance `rho_k = (N - N_k)/N_k = (1 - pi_k)/pi_k`
  (= K-1 when balanced; ~32 for rarest class in Severe setting, 0.97/0.03).
- Score -> probability (Ablation A4): (a) raw `s_k` (argmax only, not a distribution);
  **(b) sum-normalized `s_k / sum_j s_j` = DEFAULT for log-loss/ECE**; (c) softmax of logits.

### 3.4 OvO-LR
- K(K-1)/2 classifiers. Pair i<j trained only on points of C_i and C_j.
  `r_ij(x) = s(w_ij^T x)`, `r_ji = 1 - r_ij`.
- Majority voting: `v_i = sum_{j!=i} 1[r_ij > 1/2]`, predict argmax v_i, ties broken by
  `sum_{j!=i} r_ij`. Normalized votes `p_i = 2 v_i / (K(K-1))` = baseline probability.
- Pairwise coupling (Hastie & Tibshirani 1998): `mu_ij = p_i/(p_i+p_j)`, `n_ij = N_i + N_j`.
  Fixed-point: `p_i <- p_i * (sum_{j!=i} n_ij r_ij) / (sum_{j!=i} n_ij mu_ij)`, then `p <- p / sum p`.
  Stop when `||p^(t+1) - p^(t)||_1 < 1e-6`.

### 3.5 Softmax-LR
- `mu_ik = exp(w_k^T x_i) / sum_k' exp(w_k'^T x_i)`, one-hot `y_ik`.
- `L_multi(W) = -(1/N) sum_i c_i sum_k y_ik log mu_ik + (lambda/2) ||W||_F^2`
- `grad_wk = (1/N) sum_i c_i (mu_ik - y_ik) x_i + lambda w_k`
- Log-sum-exp with max-subtraction trick. Lipschitz (Bohning): `L <= (c_max/(2N)) ||X||_2^2 + lambda`.

### 3.6 Shared optimizer (ALL LR variants, no exceptions)
- Batch (or mini-batch) gradient descent, step `eta = 1/L` from bounds above.
- Zero initialization.
- Stop when `||grad||_2 < 1e-5` or after `T = 30000` iterations (proposal said 5000; raised Dec 6, see §9).

### 3.7 SVM benchmarks (scikit-learn)
- Soft-margin hinge loss; RBF kernel `exp(-gamma ||x - x'||^2)`.
- Exactly three models: **Linear SVM OvA, Linear SVM OvO, RBF-SVM OvO**.
- SVMs: report classification metrics + timing only. **No calibration metrics for SVMs.**
- Cost model: OvA ~ K N^alpha, OvO ~ (K(K-1)/2)(2N/K)^alpha.

### 3.8 Controls
- Same base learner when comparing OvA vs OvO.
- RBF 2D plots are illustration only; all quantitative comparisons use full feature space.

## 4. Datasets

Standardize features (zero mean, unit variance) using **training split statistics only**.

| Dataset | K | N | D | Max/min class | Split |
|---|---|---|---|---|---|
| Synthetic GMM grid | 4 | 2,000 per cell | 10 | 1 to 25 by design | 5-fold stratified CV, 5 seeds |
| Dry Bean (UCI) | 7 | 13,611 | 16 | 3,546 / 522 | 70/15/15 stratified |
| Glass (UCI) | 6 | 214 | 9 | 76 / 9 | stratified 5-fold outer CV, inner 3-fold tuning |
| Wine (UCI) | 3 | 178 | 13 | 71 / 48 | stratified 5-fold outer CV, inner 3-fold tuning |

Synthetic generator: `x | y=C_k ~ N(mu_k, sigma^2 I)`, `y ~ Categorical(pi)`. Class means on a
regular simplex with pairwise distance `Delta_mu`; overlap set by `Delta_mu / sigma`.
- Imbalance levels (K=4): Balanced 25:25:25:25 · Moderate 50:25:15:10 · Severe 75:15:7:3.
- Overlap levels: Low (well separated) · Medium (touching) · High (heavy mixing). Numeric values: TBD (see §9).
- Main grid: 3 imbalance x 3 overlap = 9 cells, K=4, d=10, N=2000, 5 seeds.
- 2D version: K=3, d=2, for boundary plots.
- K-scaling set: K in {3, 5, 7, 10, 15, 20}, balanced, medium overlap.

## 5. Experiment tracks

| Track | Factor | Levels | Tuning |
|---|---|---|---|
| 1A Synthetic imbalance | priors | Balanced / Moderate / Severe | 5-fold stratified CV, lambda in {1e-4..1e2} |
| 1B Synthetic overlap | Delta_mu, sigma | Low / Medium / High | 5-fold stratified CV, 5 seeds |
| 1C Scaling in K | K | {3,5,7,10,15,20} | fixed hyperparams, timing only |
| 2 Real data | natural skew | Dry Bean, Glass, Wine | matched budget: LR (lambda), SVM (C, gamma) |
| 2D visualization | x in R^2, K=3 | ambiguous / tied regions | fixed best hyperparams from validation |

1A and 1B are crossed into the full 3x3 grid.

## 6. Ablations (one factor at a time, everything else at default)

Run each on the 3x3 synthetic grid **and** all three real datasets.

| ID | Choice | Variants |
|---|---|---|
| A1 | OvO aggregation | majority voting · normalized votes · pairwise coupling |
| A2 | Regularization | lambda in {0, 1e-4, 1e-3, ..., 1e2} |
| A3 | Class weighting | c_i = 1 vs balanced c_i |
| A4 | OvA normalization | raw argmax · sum-normalized · softmax of logits |

## 7. Metrics

- Macro-F1, Balanced Accuracy, per-class recall (held-out test set).
- LR only: multiclass log-loss, ECE with **M = 15 equal-width bins**, reliability diagrams.
- Timing: training time and inference latency vs K.
- Report mean ± std over 5 seeds. Paired Wilcoxon signed-rank tests across seeds and grid cells.

## 8. Shared conventions (code contract)

Every model, from scratch or sklearn wrapper, exposes:
```python
model.fit(X, y, sample_weight=None)   # X already standardized; bias handled inside LR models
model.predict(X)        -> np.ndarray of shape (n,), int labels 0..K-1
model.predict_proba(X)  -> np.ndarray of shape (n, K), rows sum to 1 (LR models only)
```
- Labels encoded as integers 0..K-1 by the loaders.
- Fixed random seeds everywhere (NumPy, sklearn `random_state`, CV splitters).
- All results go to `results/results.csv` through `src.results.append_rows()`. The column list
  and allowed values are defined in `src/results.py` (`COLUMNS`). Unknown columns raise an error.
  SVM rows leave `log_loss`, `ece`, `n_iter`, `converged` empty.
- Do not hand-edit results CSVs. Regenerate from code.
- All constants (seeds, grid levels, splits, ECE bins) live in `src/config.py`. Import them; never
  hard-code them elsewhere.
- Standardize per split with `src.data.standardize(X_train, X_other...)`. Loaders and generators
  return unscaled data.

Folder layout:
```
src/config.py          constants (seeds, grid, splits, UCI ids)
src/results.py         results CSV schema + append_rows()
src/data/loaders.py    UCI Dry Bean / Glass / Wine (cached to data/raw/, gitignored)
src/data/synthetic.py  GMM grid, 2D K=3 set, K-scaling set
src/data/splits.py     stratified CV, inner CV, 70/15/15 split, train-only standardize
src/models/            LR from scratch (Jasmit: lr_binary.py, lr_multiclass.py), SVM wrappers (Arya) [to add]
src/eval/              metrics, plots, stats tests (Arya)               [to add]
src/runner.py          experiment runner (Omkumar, Sunday)              [to add]
tests/                 pytest checks
results/  figures/     outputs
```

## 9. Open questions / decisions log

Things the proposal does not pin down. Do not invent values silently: decide, then log here.
- [~] PROVISIONAL (Dec 5, needs team OK): `Delta_mu / sigma` Low = 4, Medium = 2, High = 1, sigma = 1.
      Pairwise Bayes error Phi(-ratio/2) is about 2.3%, 16%, 31%.
- [~] PROVISIONAL (Dec 5): N = 2000 for the 2D K=3 set and for every K in the scaling set.
- [~] PROVISIONAL (Dec 5): seeds = 0, 1, 2, 3, 4.
- [~] PROVISIONAL (Dec 5): K-scaling set uses d = max(10, K-1). Reason: a regular simplex with K
      vertices needs K-1 dimensions, so d = 10 cannot hold K = 15 or 20.
- [x] Dec 5: class labels drawn by sampling y ~ Categorical(pi) (proposal §4.1), so class counts
      vary a little around the priors.
- [x] Dec 5: all three real datasets come from the UCI repository via `ucimlrepo`
      (ids: Dry Bean 602, Glass 42, Wine 109).
- [~] PROVISIONAL (Dec 6, Arya, needs team OK; logged Dec 8): SVM grids. Linear SVMs:
      C in {1e-3, ..., 1e3} (7 values, same count as the LR lambda grid). RBF-SVM: C in {0.1, 1, 10,
      100} x gamma = mult/d with mult in {0.1, 1, 10} (12 configs, larger budget than LR's 7).
      `config.SVM_C_GRID`, `SVM_RBF_C_GRID`, `SVM_RBF_GAMMA_MULT`.
- [~] PROVISIONAL (Dec 6, Arya; logged Dec 8): tuning score for every CV tuning is Macro-F1
      (`config.TUNING_SCORE`); the proposal names none.
- [~] PROVISIONAL (Dec 6, Arya; logged Dec 8): Track 1C fixed hyperparameters lambda = 1e-2,
      C = 1, gamma_mult = 1 (`config.SCALING_FIXED`); 3 timing repeats, median reported.
- [~] PROVISIONAL (Dec 6, Arya; logged Dec 8): Track 1C also times RBF-SVM OvA (timing only, not
      one of the three benchmark models) so H3 "RBF OvO cheaper to train than OvA" can be tested.
- [x] Dec 5: results CSV schema in `src/results.py`.
- [x] Dec 5: folder layout in §8.
- [~] PROVISIONAL (Dec 6, Jasmit, needs team OK): implementation choices for the LR models that the
      proposal leaves open. (a) In OvA/OvO each binary sub-problem averages its loss over its own N'
      (for OvO, the N_i + N_j points of the pair). (b) Pairwise coupling starts from uniform p, updates
      p_i one class at a time with renormalization after each (Hastie & Tibshirani's cyclic scheme), and
      stops per sample at ||dp||_1 < 1e-6 or after COUPLING_MAX_ITER = 1000 sweeps (safeguard, not in
      the proposal). n_ij uses training class counts. (c) OvO aggregation "vote" and "norm_vote" give the
      same labels (majority vote, ties by summed r_ij) and the same probabilities (2v/(K(K-1))).
      (d) OvA aggregation "raw" has no predict_proba (not a distribution); predict is argmax w_k^T x
      for every OvA aggregation. (e) sample_weight passed to fit multiplies the class weights.
- [x] Dec 6 (Jasmit approved): T raised from 5000 to 30000 (`config.LR_MAX_ITER`). With step 1/L,
      lambda = 1e2 needed up to 27,255 iterations on the synthetic grid and Softmax on Wine at
      lambda = 1e-3 needed 21,829. Still not converging at 30000: lambda = 0 on (near-)separable data,
      where no finite minimizer exists (e.g. OvO on syn_severe_low, Softmax on Wine), and Softmax on
      Wine at lambda = 1e-4 (140,746). These keep converged = False and are reported, not dropped.
      Proposal PDF/docx updated to T = 30,000.
- [x] Dec 10 (Jasmit approved): statistical unit changed after review. Folds of one seed share
      training data and the classes of one split share a confusion matrix, so they are not
      independent. Wilcoxon tests now pair fold-averaged results over independent (dataset, seed)
      units (45 grid, 60 overall; `src/eval/stats.py`, `unit="seed"` default; `unit="fold"` keeps
      the old test). The rho_k slopes use fold-averaged per-class recall with 95% CIs from a cluster
      bootstrap over (cell, seed) units (B = 2000, seed 0) plus paired OvA - Softmax/OvO slope
      differences; Spearman r is descriptive only (`experiments/rho_test.py`). All conclusions held.
      New table T6_lr_convergence (converged / total LR fits per dataset, main comparison).
- [ ] Owner of the experiment runner: proposal §5 lists Jasmit; work distribution lists Omkumar.
      Work distribution is newer. Current owner: Omkumar.

## 10. Task tracker

Owners follow the team work distribution. Saturday = Dec 5, Sunday = Dec 6, Monday = Dec 7.
Mark `[x]` only when the code exists, runs, and is checked. Add a short note with the date.

### Omkumar — data and setup
- [x] Sat: Shared GitHub repo, folder layout, requirements.txt, fixed seeds, shared results CSV format.
      (Dec 5, branch `omkumar/saturday-setup`; repo remote already existed.)
- [x] Sat: Loaders for Dry Bean, Glass, Wine with train-only standardization and splits
      (stratified 5-fold CV for Glass and Wine; 70/15/15 for Dry Bean).
      (Dec 5: shapes and max/min class sizes match Table 1 exactly; `pytest tests` 13 passed.)
- [x] Sat: Synthetic generator: 3x3 imbalance x overlap grid (K=4, d=10, 5 seeds) and 2D K=3 version.
      (Dec 5: also K-scaling set. Overlap values PROVISIONAL, see §9.)
- [x] Sun: Experiment runner: takes model, dataset, seed; logs Macro-F1, balanced accuracy,
      log-loss, ECE, timing to the CSV.
      (Dec 7: `experiments/run_main.py` + `experiments/common.py`, --resume; `experiments/supervise.py`.)
- [x] Mon: Run full synthetic grid and real datasets once LR and SVM models plug in.
      (Dec 7: run 20261207T232251Z-400090, 1,680 rows, 6 models x 12 datasets.)

### Jasmit — from-scratch LR and math
- [x] Sat: Binary L2 LR in NumPy (loss, gradient, step 1/L, stopping rule); check against sklearn.
      (Dec 6, branch `Jasmit`, `src/models/lr_binary.py`; matches sklearn on Wine within 1e-3,
      `tests/test_lr.py`.)
- [x] Sun: OvA, OvO (voting + pairwise coupling), Softmax, with optional class weights; check on Iris or Wine.
      (Dec 6, `src/models/lr_multiclass.py`; Softmax matches sklearn multinomial; all strategies
      > 0.95 accuracy on Wine 5-fold; `pytest tests/test_lr.py` 19 passed. Choices in §9.)
- [~] Mon: Ablations A1 (voting vs coupling) and A2 (lambda sweep); equations for slides.
      (Dec 7-8: A1 and A2 run by Claude for Omkumar, see research_log. Equations for slides: open.)

### Arya — SVMs and evaluation
- [x] Sat: Wrap sklearn SVMs (linear OvA, linear OvO, RBF OvO) behind the shared fit/predict
      interface; tune C and gamma by CV. (branch `Arya`, `src/models/svm.py`; merged Dec 7.)
- [x] Sun: Metrics and plotting: results tables, reliability diagrams, 2D decision boundary plots,
      time-vs-K curves. (`src/eval/`, `experiments/make_tables.py`, `make_figures.py`.)
- [x] Mon: Ablations A3 (class weights) and A4 (OvA normalization); K-scaling timing study.
      (A4 by Arya Dec 7; A3 and K-scaling run Dec 8, runs 84057e and c1ee00.)

### Gaps (in proposal, no owner in work distribution)
- [x] K-scaling synthetic set K in {3,5,7,10,15,20} (Omkumar, Dec 5, `make_scaling`).
- [x] Paired Wilcoxon signed-rank tests (Arya, `src/eval/stats.py`; tables W_*).

### Milestones (proposal §5)
- Dec 5–6: from-scratch LR, runner, synthetic generator, loaders, CV splits.
- Dec 6–7: main runs (synthetic grid, Dry Bean / Glass / Wine), SVM benchmarks.
- Dec 7–8: ablations A1–A4, calibration plots, timing study, statistical tests.
- Dec 9: presentation.
- Dec 10–11: final report (12–14 pages) and reproducible code.

## 11. Rules for Claude in this repo

- Before writing code, check this file and the PDF for the exact spec. Quote the section you follow.
- Never change a formula, stopping rule, step size, metric definition, bin count, split, or grid
  level without logging it in §9 and getting user approval.
- Never fit scalers, tuners, or any statistic on test data.
- Never report numbers that were not produced by running code in this repo.
- LR models are NumPy from scratch. Do not use sklearn `LogisticRegression` inside them; use it
  only as a correctness check.
- Update the §10 tracker when a task is completed or blocked.

## 12. Research tracking (feeds the final report and presentation)

The final report (12–14 pages) and presentation are built from these files. Keep them current.

| File | Purpose | Update when |
|---|---|---|
| `docs/research_log.md` | Dated, append-only lab notebook: what ran, run_ids, commit, numbers, deviations | After every work session or experiment batch |
| `docs/findings.md` | Hypothesis/ablation scoreboard and claims, each with evidence | When results support, refute, or complicate a claim |
| `docs/report_outline.md` | Report sections mapped to sources; figure/table registry; deviations list | When a figure/table script exists or a section's source changes |
| `results/results.csv` | All metrics; each row carries `run_id` and `git_commit` | Written only by code (`src.results.append_rows`) |

Rules:
- Every number in the report, slides, log, or findings must trace to a `run_id` row in
  `results/results.csv`, a figure in `figures/`, or a logged command output. No exceptions.
- Run experiments from a clean commit. A `git_commit` ending in `-dirty` is not report-grade;
  re-run before citing.
- Record null and negative results, failed runs, and non-converged LR runs. Do not drop them.
- Any change from the proposal goes in §9 here and in "Deviations" in `docs/report_outline.md`.
- Keep facts (research_log) separate from interpretation (findings).
- After finishing a task, Claude adds a research_log entry before reporting the task done.

## References

1. Hastie & Tibshirani, Classification by pairwise coupling, Ann. Stat. 1998.
2. Rifkin & Klautau, In defense of one-vs-all classification, JMLR 2004.
3. Wu, Lin & Weng, Probability estimates for multi-class classification by pairwise coupling, JMLR 2004.
4. Hsu & Lin, A comparison of methods for multiclass SVMs, IEEE TNN 2002.
5. Guo et al., On calibration of modern neural networks, ICML 2017.
6. Zadrozny & Elkan, Transforming classifier scores into accurate multiclass probability estimates, KDD 2002.
7. Bohning, Multinomial logistic regression algorithm, AISM 1992.
8. Koklu & Ozkan, Multiclass classification of dry beans, Comput. Electron. Agric. 2020.
