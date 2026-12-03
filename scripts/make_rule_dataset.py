"""Log a rule policy on the rule-choosing MDP — the offline dataset of E11 ("the GC log a firmware leaves").

    python scripts/make_rule_dataset.py --exp-id ds-rand-hc90-10-s0 --policy rand --workload hc90-10 --seed 0

Logging policies (no learning; what a firmware could have run):
    rand   a uniformly random rule every macro step                      (covers everything, poor)
    alt    the fixed alternation beta 0 <-> 1                            (good, but one action per situation)
    mix    every episode (50 macro steps) one of seven rule policies drawn at random:
           fixed beta 0 / 0.5 / 1 / 2, alternation 0 <-> 1, alternation 0 <-> 2, random  (a log of several firmwares)
    cb     cost-benefit only (beta 1)
Same environment, seed and budget as one online training run of E2: RuleEnv(seed), 400 000 GC decisions =
6 250 macro steps.  One row per macro step: observation, action (index into BETAS), reward (-mean victim u,
not centred), next observation.
    -> datasets/<policy>-<workload>-s<seed>.npz and runs/<exp-id>/done.json (scripts/run_queue.py skips a finished job)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from ssdgc.rule_env import BETAS, RuleEnv  # noqa: E402

SUB = ["beta0", "beta0.5", "beta1", "beta2", "alt0-1", "alt0-2", "random"]      # what `mix` draws from
POLICIES = {"rand": ["random"], "alt": ["alt0-1"], "mix": SUB, "cb": ["beta1"]}


class Logger:
    """The logging policy: picks the sub-policy for an episode and the action for a macro step."""

    def __init__(self, policy, seed):
        self.subs = POLICIES[policy]
        self.rng = np.random.default_rng(seed + 77)
        self.k = 0                                  # macro steps under the current sub-policy
        self.sub = self.subs[0]

    def new_episode(self):
        if len(self.subs) > 1:
            self.sub = self.subs[int(self.rng.integers(len(self.subs)))]
            self.k = 0
        return SUB.index(self.sub)

    def act(self):
        s = self.sub
        if s == "random":
            a = int(self.rng.integers(len(BETAS)))
        elif s.startswith("alt"):
            cyc = [BETAS.index(float(x)) for x in s[3:].split("-")]
            a = cyc[self.k % len(cyc)]
        else:
            a = BETAS.index(float(s[4:]))
        self.k += 1
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="datasets")
    ap.add_argument("--policy", default="rand", choices=list(POLICIES))
    ap.add_argument("--workload", default="hc80-20")
    ap.add_argument("--op", type=float, default=0.14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decisions", type=int, default=400_000)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--episode-len", type=int, default=50)
    a = ap.parse_args()
    run_dir = os.path.join(a.runs, a.exp_id)
    os.makedirs(run_dir, exist_ok=True)
    name = f"{a.policy}-{a.workload}-s{a.seed}"
    out = os.path.join(a.out, name + ".npz")
    if os.path.exists(os.path.join(run_dir, "done.json")) and os.path.exists(out):
        print(f"{a.exp_id}: done already")
        return
    os.makedirs(a.out, exist_ok=True)
    n_steps = a.decisions // a.M
    env = RuleEnv(a.workload, op=a.op, M=a.M, episode_len=a.episode_len, seed=a.seed)
    log = Logger(a.policy, a.seed)
    O, A, R, O2, EP, SUBID = [], [], [], [], [], []
    ep_waf = []
    t0 = time.time()
    ep = 0
    while len(A) < n_steps:
        obs, _ = env.reset(seed=a.seed * 100_000 + ep)
        sid = log.new_episode()
        while True:
            act = log.act()
            obs2, r, term, trunc, _ = env.step(act)
            O.append(obs)
            A.append(act)
            R.append(r)
            O2.append(obs2)
            EP.append(ep)
            SUBID.append(sid)
            obs = obs2
            if term or trunc or len(A) >= n_steps:
                break
        ep_waf.append(env.episode_waf())
        ep += 1
    act = np.array(A, dtype=np.int64)
    np.savez_compressed(out, obs=np.stack(O).astype(np.float32), act=act.astype(np.int8),
                        rew=np.array(R, dtype=np.float32), obs2=np.stack(O2).astype(np.float32),
                        ep=np.array(EP, dtype=np.int32), sub=np.array(SUBID, dtype=np.int8))
    same_ep = np.array(EP[1:]) == np.array(EP[:-1])
    done = dict(exp_id=a.exp_id, dataset=name, policy=a.policy, workload=a.workload, seed=a.seed, n=len(A),
                decisions=len(A) * a.M, wall_s=round(time.time() - t0, 1),
                action_share=[round(float((act == k).mean()), 4) for k in range(len(BETAS))],
                switch_rate=round(float((act[1:] != act[:-1])[same_ep].mean()), 4),
                mean_reward=round(float(np.mean(R)), 5),
                log_waf=round(float(np.mean(ep_waf)), 5), log_waf_last20pct=round(float(np.mean(ep_waf[-max(len(ep_waf) // 5, 1):])), 5),
                sub_share={SUB[k]: round(float((np.array(SUBID) == k).mean()), 4) for k in sorted(set(SUBID))})
    json.dump(done, open(os.path.join(run_dir, "done.json"), "w"), indent=2)
    print(f"{a.exp_id}: {len(A)} steps in {done['wall_s']}s  shares={done['action_share']}  log WAF={done['log_waf']}")


if __name__ == "__main__":
    main()
