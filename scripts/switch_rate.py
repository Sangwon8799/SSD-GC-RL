"""How often does a trained rule-choosing agent change the rule from one macro step to the next?

For every selected checkpoint (best.pt) of DQN, REINFORCE (r2-*), A2C, PPO (r8-*) and the contextual bandits
(r9-linucb-*, r9-dqn-g0-*): one evaluation run on test seed 100 (fill, 3 U warm-up, 4 U measured), second half
of the chosen rules.
    switch      fraction of consecutive macro steps whose beta differs
    switch_iid  what a policy that draws every step independently with the same shares would give (1 - sum p^2)
    top2        share of the two most used rules
A fixed alternation has switch = 1; a random mixture of two rules at 50 / 50 has 0.5.
    python scripts/switch_rate.py  -> results/summary/e8_switch_rate.csv
"""
from __future__ import annotations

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
from ssdgc.rule_env import RuleAgentPolicy  # noqa: E402
from train_rule import build  # noqa: E402

WLS = ["uniform", "hc80-20", "hc90-10", "zipf1.0", "shift90-10"]
RUNS = [("dqn", "r2-dqn"), ("reinforce", "r2-reinforce"), ("a2c", "r8-a2c"), ("ppo", "r8-ppo"),
        ("linucb", "r9-linucb"), ("dqn-g0", "r9-dqn-g0")]


def one(run, wl, seed=100):
    cfg = json.load(open(os.path.join(run, "config.json")))
    agent = build(cfg)
    agent.load_state_dict(torch.load(os.path.join(run, "best.pt"), weights_only=False))
    pol = RuleAgentPolicy(agent, cfg["M"], stochastic=bool(cfg["eval_stochastic"]), acts=cfg["acts"], drop=cfg["drop"])
    waf = run_policy(pol, wl, seed, op=cfg["op"])["waf"]
    ch = np.array(pol.choices[len(pol.choices) // 2:])
    p = np.array([(ch == k).mean() for k in range(4)])
    return float((ch[1:] != ch[:-1]).mean()), float(1.0 - (p ** 2).sum()), float(np.sort(p)[-2:].sum()), waf


def run_dir(rid):
    """runs/<id> if this machine trained it, else models/<id> (a fresh clone only has models/)."""
    for root in ("runs", "models"):
        if os.path.exists(f"{root}/{rid}/best.pt"):
            return f"{root}/{rid}"
    return None


def main():
    rows = []
    for name, prefix in RUNS:
        for wl in WLS:
            dirs = [run_dir(f"{prefix}-{wl}-s{s}") for s in range(5)]
            r = [one(d, wl) for d in dirs if d]
            if not r:
                continue
            rows.append([name, wl, len(r)] + [round(st.mean(x[i] for x in r), 4) for i in range(4)])
            print(rows[-1], flush=True)
    os.makedirs("results/summary", exist_ok=True)
    with open("results/summary/e8_switch_rate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algo", "workload", "n_runs", "switch", "switch_iid", "top2", "waf_seed100"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
