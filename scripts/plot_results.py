"""Make every results graph and summary table from the raw run outputs.

    python scripts/plot_results.py          # -> results/figures/*.png, results/summary/*.csv
    python scripts/plot_results.py e8 e9    # only the named groups (e1 direct e2 curves e3 e4 timing e8 e9 e10 e11)

Reads runs/*/done.json, runs/*/eval_log.csv and results/** only; safe to re-run at any time
(experiments that have not finished yet are simply left out, and the number of seeds behind every
point is written next to it).  Confidence intervals: t-distribution 95 % over the seeds.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figures")
SUM = os.path.join(ROOT, "results", "summary")
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
WLS = ["uniform", "hc80-20", "hc90-10", "zipf1.0", "shift90-10"]
ALGOS = ["dqn", "ddqn", "dueling", "reinforce"]
NAME = {"greedy": "greedy", "cb": "cost-benefit", "fifo": "FIFO", "random": "random", "d8": "d-choices(8)",
        "cand-random": "random among candidates", "dqn": "DQN", "ddqn": "Double DQN", "dueling": "Dueling DQN",
        "reinforce": "REINFORCE+baseline"}
COL = {"greedy": "#2f5d8a", "cb": "#2e7d5b", "fifo": "#9a6a1f", "random": "#a64040", "d8": "#7a7368",
       "cand-random": "#8a8580", "dqn": "#b07a1f", "ddqn": "#1f6b75", "dueling": "#2b2b2b", "reinforce": "#b03a3a"}


def ci(v):
    n = len(v)
    m = st.mean(v)
    return (m, T975.get(n, 1.96) * st.stdev(v) / math.sqrt(n)) if n > 1 else (m, 0.0)


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def run_path(rid, name="done.json"):
    """A run's file: runs/ (just trained) first, then the copy committed under models/."""
    for root in ("runs", "models"):
        p = os.path.join(ROOT, root, rid, name)
        if os.path.exists(p):
            return p
    return os.path.join(ROOT, "runs", rid, name)


def run_mean(rid, key="best_waf"):
    p = run_path(rid)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    v = d.get(key) or d["final_waf"]
    return {wl: st.mean(x) for wl, x in v.items()}


def baseline(name, wl, op=0.14):
    if name == "cand-random":
        return [float(r["waf"]) for r in rows(os.path.join(ROOT, "results/baselines/cand.csv"))
                if r["policy"] == name and r["workload"] == wl]
    return [float(r["waf"]) for r in rows(os.path.join(ROOT, "results/baselines/e1.csv"))
            if r["policy"] == name and r["workload"] == wl and abs(float(r["op"]) - op) < 1e-9]


def e2(algo, wl, key="best_waf"):
    out = []
    for s in range(5):
        r = run_mean(f"e2-{algo}-{wl}-s{s}", key)
        if r is not None:
            out.append(r[wl])
    return out


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_e1():
    pols = ["greedy", "cb", "fifo", "d8", "random"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, op in zip(axes, (0.07, 0.14, 0.28)):
        w = 0.16
        for i, p in enumerate(pols):
            ms, hs = [], []
            for wl in WLS:
                m, h = ci(baseline(p, wl, op))
                ms.append(m)
                hs.append(h)
            ax.bar([k + (i - 2) * w for k in range(len(WLS))], ms, w, yerr=hs, color=COL[p], label=NAME[p], capsize=2)
        ax.set_xticks(range(len(WLS)))
        ax.set_xticklabels(WLS)
        ax.set_title(f"rule policies, OP {int(op * 100)}%")
        ax.set_ylabel("WAF (lower is better)")
    axes[0].legend(fontsize=8)
    save(fig, "e1_rules.png")


RULES = ["beta0", "beta0.5", "beta1", "beta2", "random-beta", "alt0-1", "alt0-2"]
RNAME = {"beta0": "beta 0 (greedy)", "beta0.5": "beta 0.5", "beta1": "beta 1 (cost-benefit)", "beta2": "beta 2",
         "random-beta": "random beta every 64", "alt0-1": "alternate 0/1 every 64", "alt0-2": "alternate 0/2 every 64",
         "dqn": "rule DQN", "reinforce": "rule REINFORCE", "dqn-pool": "rule DQN (pool of 5)",
         "reinforce-pool": "rule REINFORCE (pool of 5)"}
RCOL = {"beta0": "#2f5d8a", "beta0.5": "#1f6b75", "beta1": "#2e7d5b", "beta2": "#9a6a1f", "random-beta": "#8a8580",
        "alt0-1": "#c08a2a", "alt0-2": "#d9b36b", "dqn": "#1f6b75", "reinforce": "#b03a3a", "dqn-pool": "#2b2b2b",
        "reinforce-pool": "#7a2a2a"}


def rule_base(policy, wl):
    return [float(r["waf"]) for r in rows(os.path.join(ROOT, "results/baselines/rule.csv"))
            if r["policy"] == policy and r["workload"] == wl]


def r2(key, wl, which="best_waf"):
    kind = key.split("-")[1] if key.endswith("-pool") else wl
    algo = key.split("-")[0]
    out = []
    for s in range(5):
        r = run_mean(f"r2-{algo}-{kind if key.endswith('-pool') else wl}-s{s}", which)
        if r is not None and wl in r:
            out.append(r[wl])
    return out


def plot_e2(which="best_waf"):
    """Final design: rule-choosing agents vs fixed rules (OP 14%)."""
    keys = RULES + ["dqn", "reinforce", "dqn-pool", "reinforce-pool"]
    os.makedirs(SUM, exist_ok=True)
    with open(os.path.join(SUM, f"e2_rule_{which}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "policy", "n", "mean", "ci95_half"])
        fig, ax = plt.subplots(figsize=(12, 5.5))
        width = 0.8 / len(keys)
        for i, wl in enumerate(WLS):
            for j, k in enumerate(keys):
                v = rule_base(k, wl) if k in RULES else r2(k, wl, which)
                if not v:
                    continue
                m, h = ci(v)
                w.writerow([wl, k, len(v), round(m, 4), round(h, 4)])
                ax.errorbar(i - 0.4 + (j + 0.5) * width, m, yerr=h, fmt="s" if k in RULES else "o", color=RCOL[k],
                            mfc="white" if k in RULES else RCOL[k], label=RNAME[k] if i == 0 else None, capsize=2)
        ax.set_xticks(range(len(WLS)))
        ax.set_xticklabels(WLS)
        ax.set_ylabel("WAF at OP 14% (lower is better, 95% CI)")
        ax.set_title("E2 - rule-choosing agents vs fixed rules (agents: 5 training seeds)")
        ax.legend(fontsize=7, ncol=2)
        save(fig, f"e2_rule_{which}.png")


def plot_direct():
    """First design (choose a block directly): continuing task, gamma 0.999, 2 seeds per workload."""
    keys = ["greedy", "cb", "cand-random", "reinforce", "ddqn"]
    os.makedirs(SUM, exist_ok=True)
    with open(os.path.join(SUM, "e2a_direct.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "policy", "n", "mean", "ci95_half"])
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i, wl in enumerate(WLS):
            for j, k in enumerate(keys):
                if k in ("greedy", "cb", "cand-random"):
                    v = baseline(k, wl)
                else:
                    v = [run_mean(f"d2-{k}-g0.999-{wl}-s{s}")[wl] for s in range(5) if run_mean(f"d2-{k}-g0.999-{wl}-s{s}")]
                if not v:
                    continue
                m, h = ci(v)
                w.writerow([wl, k, len(v), round(m, 4), round(h, 4)])
                ax.errorbar(i - 0.3 + j * 0.15, m, yerr=h, fmt="s" if j < 3 else "o", color=COL[k],
                            mfc="white" if j < 3 else COL[k], label=NAME[k] if i == 0 else None, capsize=2)
        ax.set_xticks(range(len(WLS)))
        ax.set_xticklabels(WLS)
        ax.set_ylabel("WAF at OP 14%")
        ax.set_title("E2a - first design (choose a block among 8 candidates) does not beat the rules")
        ax.legend(fontsize=8)
        save(fig, "e2a_direct.png")


def plot_curves():
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, wl in zip(axes.flat, WLS):
        for a in ("dqn", "reinforce"):
            cs = []
            for s in range(5):
                p = os.path.join(ROOT, "runs", f"r2-{a}-{wl}-s{s}", "eval_log.csv")
                if os.path.exists(p):
                    cs.append([(int(r["decisions"]), float(r["eval_waf"])) for r in rows(p)])
            if not cs:
                continue
            n = min(len(c) for c in cs)
            xs = [cs[0][i][0] for i in range(n)]
            ys = [st.mean(c[i][1] for c in cs) for i in range(n)]
            lo = [min(c[i][1] for c in cs) for i in range(n)]
            hi = [max(c[i][1] for c in cs) for i in range(n)]
            ax.plot(xs, ys, color=RCOL[a], label=f"{RNAME[a]} (n={len(cs)})")
            ax.fill_between(xs, lo, hi, color=RCOL[a], alpha=0.12)
        for b in ("beta0", "beta1", "alt0-1"):
            v = rule_base(b, wl)
            if v:
                ax.axhline(st.mean(v), color=RCOL[b], ls="--", lw=1, label=RNAME[b])
        ax.set_title(wl)
        ax.set_xlabel("GC decisions")
        ax.set_ylabel("validation WAF")
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, lab, loc="center")
    save(fig, "learning_curves.png")


# ---- E8 (A2C, PPO) and E9 (bandits): same problem, same budget, same seeds as E2
CLASS = ["dqn", "reinforce", "a2c", "ppo"]
BANDIT = ["eps", "ucb", "ts", "linucb", "dqn-g0"]
RNAME.update({"a2c": "rule A2C", "ppo": "rule PPO", "eps": "eps-greedy bandit", "ucb": "UCB bandit",
              "ts": "Thompson bandit", "linucb": "LinUCB (contextual)", "dqn-g0": "DQN gamma 0 (contextual)"})
RCOL.update({"a2c": "#7a4fa3", "ppo": "#c2571a", "eps": "#6b7280", "ucb": "#4b5563", "ts": "#9ca3af",
             "linucb": "#2f5d8a", "dqn-g0": "#5b8db8"})


def run_id(k, wl, s):
    if k in ("dqn", "reinforce"):
        return f"r2-{k}-{wl}-s{s}"
    return f"r8-{k}-{wl}-s{s}" if k in ("a2c", "ppo") else f"r9-{k}-{wl}-s{s}"


def rvals(k, wl, which="best_waf"):
    out = []
    for s in range(5):
        r = run_mean(run_id(k, wl, s), which)
        if r is not None and wl in r:
            out.append(r[wl])
    return out


def done(rid):
    p = run_path(rid)
    return json.load(open(p)) if os.path.exists(p) else None


def plot_e8():
    keys = ["beta0", "beta1", "alt0-1", "alt0-2"] + CLASS
    os.makedirs(SUM, exist_ok=True)
    for which in ("best_waf", "final_waf"):
        with open(os.path.join(SUM, f"e8_class_{which}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["workload", "policy", "n", "mean", "ci95_half"])
            fig, ax = plt.subplots(figsize=(12, 5.5))
            width = 0.8 / len(keys)
            for i, wl in enumerate(WLS):
                for j, k in enumerate(keys):
                    v = rule_base(k, wl) if k in RULES else rvals(k, wl, which)
                    if not v:
                        continue
                    m, h = ci(v)
                    w.writerow([wl, k, len(v), round(m, 4), round(h, 4)])
                    ax.errorbar(i - 0.4 + (j + 0.5) * width, m, yerr=h, fmt="s" if k in RULES else "o", color=RCOL[k],
                                mfc="white" if k in RULES else RCOL[k], label=RNAME[k] if i == 0 else None, capsize=2)
            ax.set_xticks(range(len(WLS)))
            ax.set_xticklabels(WLS)
            ax.set_ylabel("WAF at OP 14% (lower is better, 95% CI)")
            ax.set_title("E8 - DQN, REINFORCE, A2C, PPO on the rule choice (5 training seeds each)")
            ax.legend(fontsize=7, ncol=2)
            save(fig, f"e8_class_{which}.png")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))                 # learning curves (validation WAF)
    for ax, wl in zip(axes.flat, WLS):
        for a in CLASS:
            cs = []
            for s in range(5):
                p = os.path.join(ROOT, "runs", run_id(a, wl, s), "eval_log.csv")
                if os.path.exists(p):
                    cs.append([(int(r["decisions"]), float(r["eval_waf"])) for r in rows(p)])
            if not cs:
                continue
            n = min(len(c) for c in cs)
            xs = [cs[0][i][0] for i in range(n)]
            ax.plot(xs, [st.mean(c[i][1] for c in cs) for i in range(n)], color=RCOL[a], label=f"{RNAME[a]} (n={len(cs)})")
        for b in ("beta1", "alt0-1"):
            v = rule_base(b, wl)
            if v:
                ax.axhline(st.mean(v), color=RCOL[b], ls="--", lw=1, label=RNAME[b])
        ax.set_title(wl)
        ax.set_xlabel("GC decisions")
        ax.set_ylabel("validation WAF")
    axes.flat[-1].axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, lab, loc="center")
    save(fig, "e8_learning_curves.png")
    with open(os.path.join(SUM, "e8_sample_efficiency.csv"), "w", newline="") as fh:   # first validation within 1 % of the run's best
        w = csv.writer(fh)
        w.writerow(["algo", "n_runs", "median_first_decisions_within_1pct", "mean_train_wall_s"])
        for a in CLASS:
            hit, wall = [], []
            for wl in WLS:
                for s in range(5):
                    p = os.path.join(ROOT, "runs", run_id(a, wl, s), "eval_log.csv")
                    d = done(run_id(a, wl, s))
                    if not os.path.exists(p) or not d:
                        continue
                    c = [(int(r["decisions"]), float(r["eval_waf"])) for r in rows(p)]
                    best = min(v for _, v in c)
                    hit.append(next(dec for dec, v in c if v <= best * 1.01))
                    wall.append(d["train_wall_s"])
            if hit:
                w.writerow([a, len(hit), st.median(hit), round(st.mean(wall), 1)])
    with open(os.path.join(SUM, "e8_ppo_diag.csv"), "w", newline="") as fh:            # the four numbers logged next to the return
        w = csv.writer(fh)
        w.writerow(["workload", "quantity", "n_seeds", "mean_first_10_episodes", "mean_last_25_episodes", "max_of_seed_mean"])
        for wl in WLS:
            for key in ("entropy", "kl", "clip_frac", "value_loss"):
                cs = []
                for s in range(5):
                    p = os.path.join(ROOT, "runs", run_id("ppo", wl, s), "train_log.csv")
                    if os.path.exists(p):
                        r = rows(p)
                        if r and key in r[0]:
                            cs.append([float(x[key]) for x in r])
                if not cs:
                    continue
                n = min(len(c) for c in cs)
                ys = [st.mean(c[i] for c in cs) for i in range(n)]
                w.writerow([wl, key, len(cs), round(st.mean(ys[:10]), 6), round(st.mean(ys[-25:]), 6), round(max(ys), 6)])


def plot_e9():
    """Bandits vs RL: test WAF of the selected and of the last policy, WAF while still learning, the arm the
    frozen bandit plays, and what each bandit believes about every arm (mean payoff = 1 - mean victim u)."""
    keys = ["beta0", "beta1", "random-beta", "alt0-1"] + BANDIT + ["dqn", "ppo"]
    with open(os.path.join(SUM, "e9_bandit_waf.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "policy", "n", "mean_selected", "ci95_selected", "mean_last", "ci95_last",
                    "train_waf_last20pct", "frac_beta0", "frac_beta0.5", "frac_beta1", "frac_beta2"])
        fig, ax = plt.subplots(figsize=(13, 5.5))
        width = 0.8 / len(keys)
        for i, wl in enumerate(WLS):
            for j, k in enumerate(keys):
                if k in RULES:
                    v = rule_base(k, wl)
                    if not v:
                        continue
                    m, h = ci(v)
                    w.writerow([wl, k, len(v), round(m, 4), round(h, 4), "", "", "", "", "", "", ""])
                else:
                    v, vl = rvals(k, wl), rvals(k, wl, "final_waf")
                    if not v:
                        continue
                    m, h = ci(v)
                    ml, hl = ci(vl)
                    ds = [d for d in (done(run_id(k, wl, s)) for s in range(5)) if d]
                    tr = [d["train_waf_last20pct"] for d in ds if "train_waf_last20pct" in d]
                    fr = [d["choices_best"][wl] for d in ds]
                    w.writerow([wl, k, len(v), round(m, 4), round(h, 4), round(ml, 4), round(hl, 4),
                                round(st.mean(tr), 4) if tr else ""] + [round(st.mean(x[b] for x in fr), 3) for b in range(4)])
                ax.errorbar(i - 0.4 + (j + 0.5) * width, m, yerr=h, fmt="s" if k in RULES else "o", color=RCOL[k],
                            mfc="white" if k in RULES else RCOL[k], label=RNAME[k] if i == 0 else None, capsize=2)
        ax.set_xticks(range(len(WLS)))
        ax.set_xticklabels(WLS)
        ax.set_ylabel("WAF at OP 14% (lower is better, 95% CI)")
        ax.set_title("E9 - bandits (no discount) vs RL agents (gamma 0.9) on the rule choice")
        ax.legend(fontsize=7, ncol=2)
        save(fig, "e9_bandit.png")
    with open(os.path.join(SUM, "e9_bandit_q.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "bandit", "beta", "n", "mean_payoff", "mean_pulls", "fixed_rule_waf"])
        for wl in WLS:
            for k in ("eps", "ucb", "ts"):
                ds = [d for d in (done(run_id(k, wl, s)) for s in range(5)) if d and "bandit_q_final" in d]
                if not ds:
                    continue
                for b, beta in enumerate(("0", "0.5", "1", "2")):
                    fx = rule_base(f"beta{beta}", wl)
                    w.writerow([wl, k, beta, len(ds), round(st.mean(d["bandit_q_final"][b] for d in ds), 5),
                                round(st.mean(d["bandit_pulls_final"][b] for d in ds), 1), round(st.mean(fx), 4) if fx else ""])


def pool_mean(rid):
    p = os.path.join(ROOT, "runs", rid, "done.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return st.mean(st.mean(v) for v in d["best_waf"].values())


def plot_group(prefix, title, fname):
    """E3/E4: rule DQN trained on the pool of five, one knob changed at a time (mean WAF over the five)."""
    g = defaultdict(list)
    for p in glob.glob(os.path.join(ROOT, "runs", f"{prefix}-*-pool-s*", "done.json")):
        rid = os.path.basename(os.path.dirname(p))
        g[rid[len(prefix) + 1:].rsplit("-pool-s", 1)[0]].append(pool_mean(rid))
    ref = [v for v in (pool_mean(f"r2-dqn-pool-s{s}") for s in range(5)) if v is not None]
    if ref:
        g["main setting"] = ref
    if len(g) < 2:
        return
    names = sorted(g, key=lambda k: (k != "main setting", k))
    os.makedirs(SUM, exist_ok=True)
    with open(os.path.join(SUM, fname.replace(".png", ".csv")), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "n", "mean", "ci95_half"])
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(names) + 1.5))
        for i, k in enumerate(names):
            m, h = ci(g[k])
            w.writerow([k, len(g[k]), round(m, 4), round(h, 4)])
            ax.errorbar(m, -i, xerr=h, fmt="o", color="#b03a3a" if k == "main setting" else "#444", capsize=2)
            ax.annotate(f"{m:.3f} (n={len(g[k])})", (m + h + 0.005, -i), va="center", fontsize=8)
        for b in ("beta1", "alt0-1"):
            ax.axvline(st.mean(st.mean(rule_base(b, wl)) for wl in WLS), color=RCOL[b], ls="--", lw=1, label=RNAME[b])
        ax.set_yticks([-i for i in range(len(names))])
        ax.set_yticklabels(names)
        ax.set_xlabel("mean WAF over the five workloads, OP 14% (95% CI) - lower is better")
        ax.set_title(title)
        ax.legend(fontsize=8)
        save(fig, fname)


def plot_timing():
    r = rows(os.path.join(ROOT, "results/timing/rules.csv"))
    if not r:
        return
    g = defaultdict(list)
    for x in r:
        g[x["rule"]].append(x)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, met in zip(axes, ("lat_mean_ms", "lat_p99_ms")):
        xs = [st.mean(float(x["waf"]) for x in v) for v in g.values()]
        ys = [st.mean(float(x[met]) for x in v) for v in g.values()]
        ax.scatter(xs, ys, s=10, color="#999", label="rule (W, tau, W_e)")
        ag = defaultdict(list)
        for p in glob.glob(os.path.join(ROOT, "runs", "e6-*", "done.json")):
            d = json.load(open(p))
            if not d["exp_id"].split("-")[2].startswith("lam"):
                continue
            algo, lam = d["exp_id"].split("-")[1], d["exp_id"].split("-")[2]
            ag[(algo, lam)].append((st.mean(e["waf"] for e in d["eval"]), st.mean(e[met] for e in d["eval"])))
        for (algo, lam), v in sorted(ag.items()):
            mx, hx = ci([a for a, _ in v])
            my, hy = ci([b for _, b in v])
            ax.errorbar(mx, my, xerr=hx, yerr=hy, fmt="o" if algo == "tabq" else "^", capsize=2,
                        label=f"{algo} {lam} (n={len(v)})")
        ax.set_xlabel("WAF")
        ax.set_ylabel(met)
        ax.set_yscale("log")
        ax.set_title(f"GC timing: {met} vs WAF (OP 28%, hc80-20)")
    axes[1].legend(fontsize=7)
    save(fig, "e6_timing_pareto.png")


# ---- E10 (real block traces): figure from the tables scripts/eval_trace.py wrote
TRACES = ["fin1", "fin2", "fin1-v20", "fin1-v4"]


def plot_e10():
    waf = rows(os.path.join(SUM, "e10_trace_waf.csv"))
    tr = rows(os.path.join(SUM, "e10_trace_transfer.csv"))
    if not waf:
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    keys = [("alt", "best fixed alternation", "#9a6a1f", "s"), ("random-beta", "random beta", "#8a8580", "s")] + \
           [(a, RNAME[a], RCOL[a], "o") for a in CLASS]
    width = 0.8 / len(keys)
    for i, t in enumerate(TRACES):
        base = [float(r["test_waf"]) for r in waf if r["trace"] == t and "best-fixed" in r["note"].split()]
        if not base:
            continue
        for j, (k, lab, col, mk) in enumerate(keys):
            if k == "alt":
                r = [x for x in waf if x["trace"] == t and "best-alt" in x["note"].split()]
            elif k == "random-beta":
                r = [x for x in waf if x["trace"] == t and x["policy"] == k]
            else:
                r = [x for x in waf if x["trace"] == t and x["kind"] == k and x["note"] == "chosen"]
            if not r:
                continue
            d = (float(r[0]["test_waf"]) / base[0] - 1) * 100
            h = None
            if k in CLASS:
                c = [x for x in tr if x["trace"] == t and x["algo"] == k and x["chosen"] == "1"]
                if c:
                    d, h = float(c[0]["diff_vs_best_fixed"]) / base[0] * 100, float(c[0]["ci95_diff_windows"]) / base[0] * 100
            ax.errorbar(i - 0.4 + (j + 0.5) * width, d, yerr=h, fmt=mk, color=col, mfc="white" if mk == "s" else col,
                        label=lab if i == 0 else None, capsize=2)
    ax.axhline(0, color="#444", lw=1)
    ax.set_xticks(range(len(TRACES)))
    ax.set_xticklabels(TRACES)
    ax.set_ylabel("WAF vs the best fixed rule of the trace, % (lower is better)")
    ax.set_title("E10 - agents trained on synthetic workloads, replayed on real block traces (test windows 1-5)")
    ax.legend(fontsize=8, ncol=2)
    save(fig, "e10_trace_diff.png")


# ---- E11 (behaviour cloning and offline RL on logged rule choices)
LOGS = ["rand", "alt", "mix"]
LOG_POLICY = {"rand": "random-beta", "alt": "alt0-1", "mix": "mix7"}
OFF = ["bc", "odqn", "cql", "iql", "bcq"]
RNAME.update({"bc": "behaviour cloning", "odqn": "DQN on the frozen log", "cql": "CQL", "iql": "IQL", "bcq": "BCQ",
              "log-policy": "the logging policy", "dqn-online": "online DQN (E2)", "mix7": "mix of 7 rule policies"})
RCOL.update({"bc": "#6b7280", "odqn": "#a64040", "cql": "#1f6b75", "iql": "#7a4fa3", "bcq": "#c2571a",
             "log-policy": "#2b2b2b", "dqn-online": "#b07a1f"})


def off_runs(algo, log, wl):
    """[(done.json, config.json)] of the finished runs — runs/ first, then the copies committed under models/."""
    out = []
    for s in range(5):
        rid = f"r11-{algo}-{log}-{wl}-s{s}"
        if os.path.exists(run_path(rid)):
            out.append((json.load(open(run_path(rid))), json.load(open(run_path(rid, "config.json")))))
    return out


DS_COLS = ["log", "workload", "seed", "n", "share_beta0", "share_beta0.5", "share_beta1", "share_beta2", "switch_rate",
           "mean_reward", "log_waf"]


def ds_rows():
    """One row per log.  The logs themselves are not kept (datasets/ is ignored); what they contained is in
    results/offline/datasets.csv.  Logs made by the experiment queue (runs/ds-<log>-<workload>-s<seed>/done.json) are
    merged into that table; any other run directory (a quick check such as ds-demo) is left out."""
    path = os.path.join(ROOT, "results", "offline", "datasets.csv")
    table = {(r["log"], r["workload"], r["seed"]): [r[c] for c in DS_COLS] for r in rows(path)} if os.path.exists(path) else {}
    fresh = False
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "ds-*", "done.json"))):
        d = json.load(open(p))
        if os.path.basename(os.path.dirname(p)) != f"ds-{d['policy']}-{d['workload']}-s{d['seed']}":
            continue
        row = [str(x) for x in [d["policy"], d["workload"], d["seed"], d["n"]] + d["action_share"] +
               [d["switch_rate"], d["mean_reward"], d["log_waf"]]]
        key = (row[0], row[1], row[2])
        fresh |= table.get(key) != row
        table[key] = row
    if fresh:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(DS_COLS)
            for key in sorted(table, key=lambda k: (k[0], k[1], int(k[2]))):
                w.writerow(table[key])
    return rows(path)


def pred_waf(d, c):
    """The WAF the learner's own Q promises for its greedy policy.  Q is in the units of the centred reward
    r - shift with r = -(mean valid ratio of the victims), so the promised mean reward is
    shift + (1 - gamma) * mean max_a Q, and in the steady state WAF = 1 / (1 - mean valid ratio)."""
    v = d["offline"].get("pred_value")
    if v is None:
        return None
    r = c["reward_shift"] + (1.0 - c["gamma"]) * v
    return 1.0 / (1.0 + r) if r > -1.0 else float("inf")


def plot_e11():
    os.makedirs(SUM, exist_ok=True)
    have = False
    for which in ("final_waf", "best_waf"):
        with open(os.path.join(SUM, f"e11_offline_{which}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["workload", "log", "policy", "n", "mean", "ci95_half"])
            fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
            keys = ["log-policy", "dqn-online"] + OFF
            width = 0.8 / len(keys)
            for ax, log in zip(axes, LOGS):
                for i, wl in enumerate(WLS):
                    for j, k in enumerate(keys):
                        if k == "log-policy":
                            v = rule_base(LOG_POLICY[log], wl)
                        elif k == "dqn-online":
                            v = rvals("dqn", wl, "best_waf")
                        else:
                            v = [st.mean(d[which][wl]) for d, _ in off_runs(k, log, wl)]
                            have = have or bool(v)
                        if not v:
                            continue
                        m, h = ci(v)
                        w.writerow([wl, log, k, len(v), round(m, 4), round(h, 4)])
                        base = st.mean(rule_base(LOG_POLICY[log], wl))
                        ax.errorbar(i - 0.4 + (j + 0.5) * width, (m / base - 1) * 100, yerr=h / base * 100,
                                    fmt="s" if k == "log-policy" else ("D" if k == "dqn-online" else "o"), color=RCOL[k],
                                    mfc="white" if k in ("log-policy", "dqn-online") else RCOL[k],
                                    label=RNAME[k] if i == 0 else None, capsize=2)
                ax.axhline(0, color="#444", lw=1)
                ax.set_xticks(range(len(WLS)))
                ax.set_xticklabels(WLS, fontsize=8)
                ax.set_title(f"log: {log} ({RNAME.get(LOG_POLICY[log], LOG_POLICY[log])})")
                ax.set_ylim(-12, 30)
            axes[0].set_ylabel("WAF vs the logging policy, % (lower is better, 95% CI over 5 seeds)")
            axes[0].legend(fontsize=7)
            fig.suptitle("E11 - learning the rule choice from a fixed log (" +
                         ("policy after the last update" if which == "final_waf" else "checkpoint chosen on validation seeds") + ")")
            save(fig, f"e11_offline_{which}.png")
    if not have:
        return
    ds = ds_rows()
    with open(os.path.join(SUM, "e11_datasets.csv"), "w", newline="") as fh:        # what the logs contain (main seeds 0-4)
        w = csv.writer(fh)
        w.writerow(["workload", "log", "n_seeds", "share_beta0", "share_beta0.5", "share_beta1", "share_beta2", "switch_rate",
                    "mean_reward", "log_waf", "pairs_seen_of_16"])
        for wl in WLS:
            for log in LOGS:
                r = [x for x in ds if x["workload"] == wl and x["log"] == log and int(x["seed"]) < 5]
                if not r:
                    continue
                sup = [sum(1 for row in d["offline"]["data_support"] for x in row if x > 0) for d, _ in off_runs("bc", log, wl)]
                w.writerow([wl, log, len(r)] + [round(st.mean(float(x[k]) for x in r), 4) for k in DS_COLS[4:8]] +
                           [round(st.mean(float(x["switch_rate"]) for x in r), 4), round(st.mean(float(x["mean_reward"]) for x in r), 5),
                            round(st.mean(float(x["log_waf"]) for x in r), 4), round(st.mean(sup), 2) if sup else ""])
    with open(os.path.join(SUM, "e11_extrapolation.csv"), "w", newline="") as fh:   # what the learners believe off the log
        w = csv.writer(fh)
        w.writerow(["workload", "log", "algo", "n", "ood_greedy", "q_in", "q_out", "pred_waf", "final_waf", "collapsed_runs"])
        for wl in WLS:
            for log in LOGS:
                for k in OFF:
                    rs = off_runs(k, log, wl)
                    if not rs:
                        continue
                    f = lambda key: [d["offline"][key] for d, _ in rs if d["offline"].get(key) is not None]  # noqa: E731
                    pw = [x for x in (pred_waf(d, c) for d, c in rs) if x is not None and x != float("inf")]
                    one = sum(1 for d, _ in rs if max(d["choices_final"][wl]) > 0.999)                      # one rule only
                    w.writerow([wl, log, k, len(rs), round(st.mean(f("ood_greedy")), 4),
                                round(st.mean(f("q_in")), 5) if f("q_in") else "", round(st.mean(f("q_out")), 5) if f("q_out") else "",
                                round(st.mean(pw), 4) if pw else "", round(st.mean(st.mean(d["final_waf"][wl]) for d, _ in rs), 4), one])
    fig, ax = plt.subplots(figsize=(9, 4.5))                                         # greedy actions outside the log
    width = 0.8 / len(OFF)
    for j, k in enumerate(OFF):
        for i, log in enumerate(LOGS):
            v = [d["offline"]["ood_greedy"] for wl in WLS for d, _ in off_runs(k, log, wl)]
            if v:
                ax.bar(i - 0.4 + (j + 0.5) * width, st.mean(v) * 100, width * 0.9, color=RCOL[k], label=RNAME[k] if i == 0 else None)
    ax.set_xticks(range(len(LOGS)))
    ax.set_xticklabels([f"log: {x}" for x in LOGS])
    ax.set_ylabel("states of the log whose greedy action the log never took there, %")
    ax.set_title("E11 - extrapolation: how often the learned policy leaves the log")
    ax.legend(fontsize=8)
    save(fig, "e11_out_of_log.png")


def main():
    """python scripts/plot_results.py            -> every figure and summary table
    python scripts/plot_results.py e8 e9      -> only the named groups"""
    jobs = {
        "e1": plot_e1,
        "direct": plot_direct,
        "e2": lambda: (plot_e2("best_waf"), plot_e2("final_waf")),
        "curves": plot_curves,
        "e3": lambda: plot_group("r3-dqn", "E3 - rule DQN, one knob at a time", "e3_rule.png"),
        "e4": lambda: plot_group("r4-dqn", "E4 - ablation (rule DQN)", "e4_rule.png"),
        "timing": plot_timing,
        "e8": plot_e8,
        "e9": plot_e9,
        "e10": plot_e10,
        "e11": plot_e11,
    }
    names = sys.argv[1:] or list(jobs)
    for n in names:
        if n not in jobs:
            raise SystemExit(f"unknown group {n!r} - one of {', '.join(jobs)}")
        jobs[n]()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
