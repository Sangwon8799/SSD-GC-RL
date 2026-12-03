"""Choose the PPO / A2C setting from the tuning runs (r8t-*) by the validation WAF, then write queues/class.json.

For every setting: the selected checkpoint's validation WAF (done.json "best_val"), averaged over the tuning
seeds, divided by the same number of the first setting in the grid on that workload, averaged over the tuning
workloads.  The smallest ratio wins.  Test seeds are never looked at.  -> results/summary/e8_tuning.csv
    python scripts/pick_tuned.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import experiments as ex  # noqa: E402


def val(algo, name, wl):
    v, t = [], []
    for s in ex.TUNE_SEEDS:
        p = f"runs/r8t-{algo}-{name}-{wl}-s{s}/done.json"
        if os.path.exists(p):
            d = json.load(open(p))
            v.append(d["best_val"])
            t.append(float(np.mean(d["best_waf"][wl])))
    return (float(np.mean(v)) if v else float("nan")), (float(np.mean(t)) if t else float("nan")), len(v)


def main():
    rows, chosen = [], {}
    for algo, grid in (("ppo", ex.PPO_GRID), ("a2c", ex.A2C_GRID)):
        base = {wl: val(algo, grid[0][0], wl)[0] for wl in ex.TUNE_WORKLOADS}
        score = {}
        for name, extra in grid:
            ratios = []
            for wl in ex.TUNE_WORKLOADS:
                v, t, n = val(algo, name, wl)
                ratios.append(v / base[wl])
                rows.append([algo, name, " ".join(extra), wl, n, round(v, 5), round(t, 5)])
            score[name] = float(np.mean(ratios))
            rows.append([algo, name, " ".join(extra), "mean-ratio", "", round(score[name], 5), ""])
        ok = {k: v for k, v in score.items() if v == v}
        best = min(ok, key=ok.get)
        chosen[algo] = (best, dict(grid)[best])
        print(algo, {k: round(v, 4) for k, v in score.items()}, "->", best)
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/e8_tuning.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algo", "setting", "args", "workload", "n_seeds", "val_waf", "test_waf"])
        w.writerows(rows)
    json.dump({a: {"setting": n, "args": e} for a, (n, e) in chosen.items()}, open("results/summary/e8_chosen.json", "w"), indent=1)
    q = ex.e8(chosen["ppo"][1], chosen["a2c"][1]) + ex.e9()
    json.dump(q, open("queues/class.json", "w"), indent=1)
    print("class queue:", len(q), "jobs")


if __name__ == "__main__":
    main()
