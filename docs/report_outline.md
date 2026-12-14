# Final report and presentation plan

Deliverables (proposal §5): presentation Dec 9; final report Dec 10–11, course template,
12–14 pages, plus reproducible code. Report is written from the tracked information here; no template dependency.

Rule: every number, table, and figure in the report comes from `results/results.csv` or
`figures/` produced by scripts in this repo. Record the producing script here.

## Outline (section -> source)

| # | Section | Source in repo | Owner | Status |
|---|---|---|---|---|
| 1 | Introduction and motivation | proposal §2; draft notes in docs/report_draft.md | | notes drafted |
| 2 | Related work | proposal references 1–8 | | todo |
| 3 | Method: LR family math (binary, OvA, OvO voting/coupling, Softmax, optimizer) | CLAUDE.md §3, proposal §3, `src/models/lr_*.py` | Jasmit | code done |
| 4 | Method: SVM benchmarks and controls | proposal §3.7–3.8 | Arya | todo |
| 5 | Experimental setup: datasets, splits, tuning, metrics | CLAUDE.md §4–7, `src/config.py`, research_log 2026-12-05 | Omkumar | todo |
| 6 | Results: imbalance x overlap grid (H1, H2) | findings.md | | todo |
| 7 | Results: real datasets | findings.md | | todo |
| 8 | Results: K scaling (H3) | findings.md | | todo |
| 9 | Ablations A1–A4 | findings.md | | todo |
| 10 | Discussion, limitations, deviations from proposal | findings.md, CLAUDE.md §9 | | todo |
| 11 | Conclusion | | | todo |
| A | Appendix: reproducibility (commands, seeds, versions, commit) | requirements.txt, research_log | Omkumar | todo |

## Figure and table registry

Register each figure/table when its script exists. ID is used in the report and slides.

| ID | Content | Script | Output file | Data filter | Status |
|---|---|---|---|---|---|
| T1 | Datasets (K, N, D, class sizes) | `src/data/loaders.py` (values verified 2026-12-05) | — | — | data ready |
| T2 | Main grid: Macro-F1, BA, minority (class K-1) recall, LR ECE / log-loss per model x cell | `experiments/make_tables.py` | results/tables/T2_grid_*.{md,tex,csv} | track=1A1B_grid, ablation=none, run 20261207T232251Z-400090 | done 2026-12-07 |
| T3 | Real data: Macro-F1, BA, log-loss, ECE per model x dataset | `experiments/make_tables.py` | results/tables/T3_real_*.{md,tex,csv} | track=2_real, ablation=none, run 20261207T232251Z-400090 | done 2026-12-07 |
| W | Paired Wilcoxon: LR strategies (Macro-F1, ECE, log-loss), linear SVM OvA vs OvO, A1, A3, A4 | `experiments/make_tables.py` | results/tables/W_*.{md,tex,csv} | per table | grid + A4 done 2026-12-07; A1, A3 done 2026-12-08 |
| H2ρ | Recall gap and recall slope vs rho_k (contribution (ii)) | `experiments/rho_test.py` via make_tables | results/tables/H2_rho_{gap,slope}.{md,tex,csv} | track=1A1B_grid, learner=lr, ablation none + A3 balanced | done 2026-12-08 |
| T4 | Ablations A1–A4 (A2 also: share of converged fits per lambda) | `experiments/make_tables.py` | results/tables/T4_A*_*.{md,tex,csv} | ablation=A1..A4 | A4, A1 done 2026-12-07; A2, A3 done 2026-12-08 |
| F1 | Pipeline diagram | proposal Figure 1 | | — | reuse |
| F2 | 2D decision boundaries (OvA / OvO / Softmax, LR and RBF-SVM) | `experiments/boundary_2d.py` | figures/F2_boundaries_2d_{medium,high}.{png,pdf} | make_2d seed 0, fold 0 (no CSV rows) | done 2026-12-08 |
| F3 | Reliability diagrams (ECE in panel = pooled over seeds/folds) | `experiments/make_figures.py` | figures/F3_reliability_<dataset>.{png,pdf} | proba of run 20261207T232251Z-400090 | done 2026-12-08 |
| F4 | Per-class recall vs rho_k (none vs balanced) | `experiments/make_figures.py` | figures/F4_recall_vs_rho*.{png,pdf} | ablation=A3, track=1A1B_grid, learner=lr | done 2026-12-08 |
| F5 | Train / inference time vs K | `experiments/make_figures.py` | figures/F5_*_vs_K*.{png,pdf}; tables T5_scaling_* | track=1C_scaling, run 20261208T165841Z-c1ee00 | done 2026-12-08 |

## Deviations from proposal (must appear in report §10)

Copy each confirmed item from CLAUDE.md §9 here with its justification.
- K-scaling set uses d = max(10, K-1) instead of d = 10 (simplex needs K-1 dims).
- Optimizer iteration cap T = 30,000 instead of 5,000 (approved by Jasmit Dec 6): large-lambda runs need up to ~27k steps at step 1/L.
- (Pending team OK) LR implementation choices: per-sub-problem loss averaging, coupling init/scheme/cap. See CLAUDE.md §9.
