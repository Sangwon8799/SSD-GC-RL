"""E10 — the trained rule-choosing agents on real block traces (evaluation only, no training).

    python scripts/eval_trace.py --trace fin1=traces/fin1.npy [--trace fin2=traces/fin2.npy ...] [--summary-only]
    python scripts/eval_trace.py --trace fin1=traces/fin1.npy --only r2-dqn-hc90-10-s0 --out results/trace-demo   # a quick check

A trace is the LPN array written by scripts/prep_spc.py (page writes in trace order, numbered by first appearance).
The device is the one of every other experiment (256 blocks x 64 pages, OP 14 %, U logical pages); a trace page
number is folded onto it with `lpn % U`.

A trace is one fixed sequence, so there are no random test seeds.  Instead the trace is cut into six equal
consecutive parts and the first 7 U page writes of each part are one evaluation window, replayed exactly like a
synthetic test run: sequential fill, 3 U warm-up, 4 U measured (windows never overlap).
    window 0      selection window: for every algorithm, which training workload's agents to take
    windows 1-5   test windows: every number that is reported
Policies: fixed beta (4), a random beta every 64 GCs, the two fixed alternations, and every selected checkpoint
(models/<run>/best.pt) of DQN, REINFORCE (r2-*), A2C, PPO (r8-*) — trained on the synthetic workloads only.

Writes (idempotent, one row per policy x window):
    results/trace/eval_<trace>.csv        policy, kind, trained_on, trace, window, waf
    results/trace/trace_stats.csv         skew of every window and of the synthetic workloads (same estimator)
    results/summary/e10_trace_waf.csv     per trace: baselines (best-fixed = lowest on the test windows, sel-fixed =
                                          lowest on window 0) and, per algorithm, the group chosen on window 0
    results/summary/e10_trace_transfer.csv  per trace x algorithm x training workload: test-window mean
With --out DIR everything (the summaries too) goes to DIR, so a quick check leaves the committed results alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ssdgc.env import run_policy  # noqa: E402
from ssdgc.ftl import FTL  # noqa: E402
from ssdgc.rule_env import BETAS, AlternateBeta, FixedBeta, RandomBeta, RuleAgentPolicy  # noqa: E402
from ssdgc.workloads import make_workload  # noqa: E402
from train_rule import build  # noqa: E402

N_WIN = 6                                   # window 0 = selection, 1..5 = test
WARM, MEAS = 3.0, 4.0
SYNTH = ["uniform", "hc80-20", "hc90-10", "zipf1.0", "shift90-10"]
ALGOS = [("dqn", "r2-dqn"), ("reinforce", "r2-reinforce"), ("a2c", "r8-a2c"), ("ppo", "r8-ppo")]
BASELINES = [f"beta{b:g}" for b in BETAS] + ["random-beta", "alt0-1", "alt0-2"]
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}
OUT = "results/trace"                       # --out replaces both
SUMDIR = "results/summary"


def ci95(v):
    return T95[len(v)] * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else float("nan")


def windows(lpns, U):
    """The six evaluation windows: the first 7 U writes of each sixth of the trace."""
    n, w = len(lpns), int((WARM + MEAS) * U)
    part = n // N_WIN
    if part < w:
        raise SystemExit(f"trace too short: {n} page writes < {N_WIN} x {w}")
    return [(k * part, lpns[k * part:k * part + w]) for k in range(N_WIN)]


def skew(x, U):
    """Share of the writes that goes to the most-written 10 % / 20 % of the device's logical pages,
    the fraction of logical pages written at all, counted over one window."""
    c = np.sort(np.bincount(x % U, minlength=U))[::-1]
    cs = np.cumsum(c) / c.sum()
    return float(cs[int(0.1 * U) - 1]), float(cs[int(0.2 * U) - 1]), float((c > 0).mean())


def agents():
    """(run id, algorithm, training workload) of every selected checkpoint that exists."""
    out = []
    for algo, prefix in ALGOS:
        for wl in SYNTH + ["pool"]:
            for s in range(5):
                rid = f"{prefix}-{wl}-s{s}"
                if os.path.exists(f"models/{rid}/best.pt"):
                    out.append((rid, algo, wl))
    return out


def load(rid):
    cfg = json.load(open(f"models/{rid}/config.json"))
    ag = build(cfg)
    ag.load_state_dict(torch.load(f"models/{rid}/best.pt", weights_only=False))
    return cfg, ag


def baseline(name, k):
    if name == "random-beta":
        return RandomBeta(64, 100 + k)
    if name.startswith("alt"):
        return AlternateBeta(tuple(float(x) for x in name[3:].split("-")), 64)
    return FixedBeta(float(name[4:]))


def evaluate(name, lpns, only=None):
    U = FTL(256, 64, 0.14).U
    wins = windows(lpns, U)
    path = f"{OUT}/eval_{name}.csv"
    done = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.add((r["policy"], r["window"]))
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(["policy", "kind", "trained_on", "trace", "window", "waf"])
    for k, (_, win) in enumerate(wins):
        for b in BASELINES:
            if (b, str(k)) in done:
                continue
            r = run_policy(baseline(b, k), "trace", 0, warmup=WARM, measure=MEAS, trace_lpns=win)
            w.writerow([b, "baseline", "-", name, k, round(r["waf"], 5)])
            fh.flush()
    todo = agents()
    if only:
        todo = [a for a in todo if a[0] in only]
    for i, (rid, algo, wl) in enumerate(todo):
        if all((rid, str(k)) in done for k in range(N_WIN)):
            continue
        cfg, ag = load(rid)
        for k, (_, win) in enumerate(wins):
            if (rid, str(k)) in done:
                continue
            pol = RuleAgentPolicy(ag, cfg["M"], stochastic=bool(cfg["eval_stochastic"]), acts=cfg["acts"], drop=cfg["drop"])
            r = run_policy(pol, "trace", 0, op=cfg["op"], warmup=WARM, measure=MEAS, trace_lpns=win)
            w.writerow([rid, algo, wl, name, k, round(r["waf"], 5)])
            fh.flush()
        if (i + 1) % 20 == 0:
            print(f"  {name}: {i + 1}/{len(todo)} agents", flush=True)
    fh.close()
    return wins


def stats(traces):
    """Skew of what the device is asked to write: every trace window, and the synthetic workloads measured the
    same way (7 U writes, test seeds 100-104)."""
    U = FTL(256, 64, 0.14).U
    rows = []
    for wl in SYNTH:
        for seed in (100, 101, 102, 103, 104):
            x = make_workload(wl, U, seed).take(int((WARM + MEAS) * U))
            rows.append([wl, "synthetic", seed, "", len(x), ""] + [round(v, 4) for v in skew(x, U)])
    for name, lpns in traces:
        for k, (start, win) in enumerate(windows(lpns, U)):
            rows.append([name, "trace", k, start, len(win), len(np.unique(win))] + [round(v, 4) for v in skew(win, U)])
        rows.append([name, "trace-whole", "", 0, len(lpns), int(lpns.max()) + 1] + [round(v, 4) for v in skew(lpns, U)])
    with open(f"{OUT}/trace_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "kind", "seed_or_window", "start", "page_writes", "distinct_pages_before_folding",
                    "top10_share", "top20_share", "touched_frac"])
        w.writerows(rows)


def summary(names):
    """Per trace: the baselines on the test windows; per algorithm the training workload chosen on window 0 and
    its five seeds on the test windows (seed mean over windows -> mean and 95 % CI over the five seeds)."""
    rows, trans, chosen = [], [], {}
    for name in names:
        path = f"{OUT}/eval_{name}.csv"
        if not os.path.exists(path):
            continue
        d = list(csv.DictReader(open(path)))
        waf = {(r["policy"], int(r["window"])): float(r["waf"]) for r in d}
        info = {r["policy"]: (r["kind"], r["trained_on"]) for r in d}
        test = list(range(1, N_WIN))
        base = {b: [waf[(b, k)] for k in test] for b in BASELINES if (b, 1) in waf}
        fixed = {b: st.mean(v) for b, v in base.items() if b.startswith("beta")}
        best_fixed = min(fixed, key=fixed.get)
        alt = {b: st.mean(v) for b, v in base.items() if b.startswith("alt")}
        best_alt = min(alt, key=alt.get)
        sel_fixed = min(fixed, key=lambda b: waf[(b, 0)])               # the fixed rule window 0 would have picked
        for b, v in base.items():
            note = " ".join(t for t, on in (("best-fixed", b == best_fixed), ("sel-fixed", b == sel_fixed),
                                            ("best-alt", b == best_alt)) if on)
            rows.append([name, b, "baseline", "-", round(waf[(b, 0)], 4), round(st.mean(v), 4), "", round(ci95(v), 4),
                         len(v), note])
        chosen[name] = {"best_fixed": best_fixed, "sel_fixed": sel_fixed, "best_alt": best_alt}
        for algo, _ in ALGOS:
            groups = {}
            for pol, (kind, wl) in info.items():
                if kind == algo:
                    groups.setdefault(wl, []).append(pol)
            sel = {wl: st.mean(waf[(p, 0)] for p in ps) for wl, ps in groups.items() if wl != "pool"}
            if not sel:
                continue
            pick = min(sel, key=sel.get)
            chosen[name][algo] = {"trained_on": pick, "selection_waf": {k: round(v, 4) for k, v in sel.items()}}
            for wl, ps in sorted(groups.items()):
                seed_means = [st.mean(waf[(p, k)] for k in test) for p in sorted(ps)]
                win_means = [st.mean(waf[(p, k)] for p in ps) for k in test]
                diff = [wm - waf[(best_fixed, k)] for wm, k in zip(win_means, test)]      # paired by window
                trans.append([name, algo, wl, len(ps), round(st.mean(waf[(p, 0)] for p in ps), 4),
                              round(st.mean(seed_means), 4), round(ci95(seed_means), 4),
                              round(st.mean(diff), 4), round(ci95(diff), 4), int(wl == pick)])
                if wl == pick or wl == "pool":
                    rows.append([name, f"{algo}:{wl}", algo, wl, round(st.mean(waf[(p, 0)] for p in ps), 4),
                                 round(st.mean(seed_means), 4), round(ci95(seed_means), 4), round(ci95(win_means), 4),
                                 len(ps), "chosen" if wl == pick else "pool"])
    os.makedirs(SUMDIR, exist_ok=True)
    with open(f"{SUMDIR}/e10_trace_waf.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trace", "policy", "kind", "trained_on", "selection_window_waf", "test_waf", "ci95_seeds",
                    "ci95_windows", "n", "note"])
        w.writerows(rows)
    with open(f"{SUMDIR}/e10_trace_transfer.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trace", "algo", "trained_on", "n_seeds", "selection_window_waf", "test_waf", "ci95_seeds",
                    "diff_vs_best_fixed", "ci95_diff_windows", "chosen"])
        w.writerows(trans)
    json.dump(chosen, open(f"{SUMDIR}/e10_trace_chosen.json", "w"), indent=1)
    for r in rows:
        if r[9]:
            print(r)


def main():
    global OUT, SUMDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", default=[], help="name=path.npy (repeatable)")
    ap.add_argument("--only", default="", help="comma-separated run ids (a quick check); default = every agent")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--out", default=OUT, help="where the per-trace tables go (default results/trace)")
    a = ap.parse_args()
    if a.out != OUT:
        OUT = SUMDIR = a.out
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    pairs = [t.split("=", 1) for t in a.trace]
    names = [n for n, _ in pairs] or sorted(f[5:-4] for f in os.listdir(OUT) if f.startswith("eval_"))
    if not a.summary_only:
        traces = [(n, np.load(p)) for n, p in pairs]
        if not a.no_stats:
            stats(traces)
        only = set(x for x in a.only.split(",") if x)
        for n, lpns in traces:
            evaluate(n, lpns, only or None)
            print(n, "done", flush=True)
    summary(names)


if __name__ == "__main__":
    main()
