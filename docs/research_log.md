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
