"""Unattended supervisor: keep re-running a resumable experiment until it finishes.

Runs `python -m <module> --resume --jobs J`. If it exits without its final "done:" line (killed for
memory, worker crash, any error), waits, steps J down the ladder and runs it again; --resume skips
rows already written. When the run is complete (expected row count reached), optionally rebuilds
tables and commits results. Progress goes to results/logs/supervise_<name>.status.

    python -m experiments.supervise --module experiments.ablation_a2_lambda --name a2 \
        --ablation A2 --expected 6720 --jobs 4 3 2 --tables --commit
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config

LOGS = config.RESULTS_DIR / "logs"


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def count_rows(ablation, track=None):
    if not config.RESULTS_CSV.exists():
        return 0
    df = pd.read_csv(config.RESULTS_CSV, usecols=["ablation", "track", "git_commit"], dtype=str,
                     keep_default_na=False)
    m = (df["ablation"] == ablation) & ~df["git_commit"].str.endswith("-dirty")
    if track:
        m &= df["track"] == track
    return int(m.sum())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--module", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--ablation", required=True, help="ablation value of the rows, to count them")
    p.add_argument("--track", default=None, help="also filter the row count on this track")
    p.add_argument("--expected", type=int, required=True, help="row count when complete")
    p.add_argument("--jobs", nargs="+", type=int, default=[4, 3, 2], help="worker ladder")
    p.add_argument("--max-attempts", type=int, default=30)
    p.add_argument("--wait", type=int, default=90, help="seconds before a restart")
    p.add_argument("--tables", action="store_true", help="run experiments.make_tables at the end")
    p.add_argument("--commit", action="store_true", help="git commit results at the end")
    a = p.parse_args(argv)

    LOGS.mkdir(parents=True, exist_ok=True)
    status = LOGS / f"supervise_{a.name}.status"

    def say(msg):
        line = f"{stamp()}  {msg}"
        print(line, flush=True)
        with open(status, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    level = 0
    for attempt in range(1, a.max_attempts + 1):
        have = count_rows(a.ablation, a.track)
        if have >= a.expected:
            say(f"complete before attempt {attempt}: {have}/{a.expected} rows")
            break
        jobs = a.jobs[min(level, len(a.jobs) - 1)]
        log = LOGS / f"{a.name}_attempt{attempt}.log"
        say(f"attempt {attempt}: {have}/{a.expected} rows, --jobs {jobs}, log {log.name}")
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, "-m", a.module, "--resume", "--jobs", str(jobs)],
                                cwd=config.ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        last = lines[-1] if lines else ""
        if rc == 0 and last.startswith("done:"):
            say(f"attempt {attempt} finished: {last}")
            continue  # loop re-checks the row count
        say(f"attempt {attempt} failed: exit {rc}; last line: {last[:200]}")
        level += 1
        time.sleep(a.wait)
    else:
        say(f"GAVE UP after {a.max_attempts} attempts: {count_rows(a.ablation, a.track)}/{a.expected} rows")
        return 1

    if a.tables:
        rc = subprocess.run([sys.executable, "-m", "experiments.make_tables"], cwd=config.ROOT,
                            env=env, capture_output=True, text=True)
        say(f"make_tables exit {rc.returncode}" + (f": {rc.stderr[-300:]}" if rc.returncode else ""))
    if a.commit:
        subprocess.run(["git", "add", "results/results.csv", "results/tables"], cwd=config.ROOT)
        rc = subprocess.run(["git", "commit", "-q", "-m",
                             f"results: {a.name} complete ({count_rows(a.ablation, a.track)} rows) + tables "
                             f"(unattended supervisor)\n\nCo-Authored-By: Claude Opus 5.5 "
                             f"<noreply@anthropic.com>"], cwd=config.ROOT)
        say(f"git commit exit {rc.returncode}")
    say("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
