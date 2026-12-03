"""Choose the reward scale of CQL and IQL from the tuning runs (r11t-*), then write queues/offline.json.

For every setting: the validation WAF of the policy after the last update (the last row of eval_log.csv — no
checkpoint selection, the log alone produced that policy), averaged over the tuning seeds, divided by the same
number of the first setting in the grid on that (workload, log), averaged over the tuning workloads and the three
logs.  The smallest ratio wins.  Test seeds are never looked at.  The frozen-log DQN and BCQ take the scale chosen
for CQL; behaviour cloning has no reward.  -> results/summary/e11_tuning.csv, e11_chosen.json
    python scripts/pick_offline.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import experiments as ex  # noqa: E402


def last_val(run):
    rows = list(csv.DictReader(open(os.path.join(run, "eval_log.csv"))))
    return float(rows[-1]["eval_waf"])


def val(algo, name, wl, log):
    last, best = [], []
    for s in ex.TUNE_SEEDS:
        run = f"runs/r11t-{algo}-{name}-{log}-{wl}-s{s}"
        if os.path.exists(os.path.join(run, "done.json")):
            last.append(last_val(run))
            best.append(json.load(open(os.path.join(run, "done.json")))["best_val"])
    nan = float("nan")
    return (float(np.mean(last)) if last else nan), (float(np.mean(best)) if best else nan), len(last)


def main():
    rows, chosen = [], {}
    for algo, grid in ex.OFF_GRID.items():
        cells = [(wl, log) for wl in ex.TUNE_WORKLOADS for log in ex.OFF_DATASETS]
        base = {c: val(algo, grid[0][0], *c)[0] for c in cells}
        score = {}
        for name, extra in grid:
            ratios = []
            for wl, log in cells:
                v, b, n = val(algo, name, wl, log)
                ratios.append(v / base[(wl, log)])
                rows.append([algo, name, " ".join(extra), wl, log, n, round(v, 5), round(b, 5)])
            score[name] = float(np.mean(ratios))
            rows.append([algo, name, " ".join(extra), "mean-ratio", "", "", round(score[name], 5), ""])
        ok = {k: v for k, v in score.items() if v == v}
        best = min(ok, key=ok.get)
        chosen[algo] = (best, dict(grid)[best])
        print(algo, {k: round(v, 4) for k, v in score.items()}, "->", best)
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/e11_tuning.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algo", "setting", "args", "workload", "log", "n_seeds", "last_val_waf", "best_val_waf"])
        w.writerows(rows)
    extra = {"cql": chosen["cql"][1], "iql": chosen["iql"][1], "odqn": chosen["cql"][1], "bcq": chosen["cql"][1]}
    out = {a: {"setting": n, "args": e} for a, (n, e) in chosen.items()}
    out["odqn"] = out["bcq"] = dict(out["cql"], note="the scale chosen for CQL")
    json.dump(out, open("results/summary/e11_chosen.json", "w"), indent=1)
    q = ex.e11(extra)
    json.dump(q, open("queues/offline.json", "w"), indent=1)
    print("offline queue:", len(q), "jobs")


if __name__ == "__main__":
    main()
