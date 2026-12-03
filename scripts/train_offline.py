"""Train one learner on a fixed log of rule choices (E11, idempotent) — the environment is never used to learn.

    python scripts/make_rule_dataset.py --exp-id ds-rand-hc90-10-s0 --policy rand --workload hc90-10 --seed 0
    python scripts/train_offline.py --exp-id r11-cql-rand-hc90-10-s0 --algo cql \
        --dataset datasets/rand-hc90-10-s0.npz --workload hc90-10 --seed 0

--algo: bc (behaviour cloning, lecture week 11) | odqn (DQN on the frozen log) | cql | iql | bcq (week 12).

Budget: the log holds as many transitions as one online run sees (6 250 macro steps = 400 000 GC decisions);
--updates gradient steps (default: one per two logged transitions = 3 125) on minibatches of --batch (256), i.e.
128 passes over the log.
The environment appears only for scoring, exactly like the online runs: validation seeds every --eval-every
updates (written to eval_log.csv; best.pt = the checkpoint with the lowest validation WAF) and the test seeds
100-104 at the end.  done.json reports both
    final_waf   the policy after the last update — nothing but the log was used to get it
    best_waf    the checkpoint chosen on the validation seeds (the protocol of the online agents)
and what the learner believes about actions the log does not contain (`offline` in done.json: ood_greedy,
rare_greedy, q_in, q_out, pred_value — see diagnose()).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ssdgc.agents.rule_offline import OFFLINE, build_offline  # noqa: E402
from ssdgc.rule_env import BETAS, N_RULE_FEAT  # noqa: E402
from train_rule import evaluate  # noqa: E402

PREV0 = 7                                   # the observation's last four numbers: one-hot of the previous rule


def support(obs, act, n_act):
    """Which actions the log took in which situation.  Situation = the previous rule (part of the observation).
    Returns count[prev, a]."""
    prev = obs[:, PREV0:PREV0 + n_act].argmax(1)
    c = np.zeros((n_act, n_act), dtype=np.int64)
    np.add.at(c, (prev, act), 1)
    return c


RARE = 0.05                                 # an action the log took in under 5 % of its visits to a situation is "rare"


def diagnose(agent, obs, act, n_act):
    """What the learner says on the states of the log.
    q_in / q_out   mean Q of the actions the log took / never took in that situation (reward units)
    ood_greedy     share of states whose greedy action the log never took in that situation
    rare_greedy    share of states whose greedy action the log took in under 5 % of its visits to that situation
    pred_value     mean Q(s, greedy action): the return the learner promises for its own policy"""
    cnt = support(obs, act, n_act)
    prev = obs[:, PREV0:PREV0 + n_act].argmax(1)
    seen = cnt[prev] > 0                                        # (N, n_act)
    freq = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    g = agent.greedy_batch(obs)
    rows = np.arange(len(g))
    out = {"greedy_share": [round(float((g == k).mean()), 4) for k in range(n_act)],
           "ood_greedy": round(float((~seen[rows, g]).mean()), 4),
           "rare_greedy": round(float((freq[prev, g] < RARE).mean()), 4)}
    q = agent.q_all(obs)
    if q is not None:
        out["q_mean"] = [round(float(q[:, k].mean()), 5) for k in range(n_act)]
        out["q_in"] = round(float(q[seen].mean()), 5)
        out["q_out"] = round(float(q[~seen].mean()), 5) if (~seen).any() else None
        out["q_data"] = round(float(q[np.arange(len(act)), act].mean()), 5)
        out["pred_value"] = round(float(q[rows, g].mean()), 5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--algo", default="cql", choices=list(OFFLINE))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workload", default="hc80-20")
    ap.add_argument("--op", type=float, default=0.14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=0, help="gradient steps (0 = one per two logged transitions)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--reward-scale", type=float, default=1.0, help="r' = (r - mean r of the log) * scale")
    ap.add_argument("--target-rho", type=float, default=0.005, help="soft target update")
    ap.add_argument("--cql-alpha", type=float, default=1.0)
    ap.add_argument("--iql-tau", type=float, default=0.7, help="IQL: expectile")
    ap.add_argument("--iql-beta", type=float, default=3.0, help="IQL: inverse temperature of the policy weights")
    ap.add_argument("--iql-clip", type=float, default=100.0)
    ap.add_argument("--bcq-threshold", type=float, default=0.3)
    ap.add_argument("--bcq-lambda", type=float, default=0.75)
    ap.add_argument("--eval-every", type=int, default=625)
    ap.add_argument("--final-eval-seeds", default="100,101,102,103,104")
    a = ap.parse_args()
    torch.set_num_threads(1)
    run_dir = os.path.join(a.runs, a.exp_id)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "done.json")):
        print(f"{a.exp_id}: done already")
        return
    d = np.load(a.dataset)
    obs, act, rew, obs2 = d["obs"], d["act"].astype(np.int64), d["rew"].astype(np.float32), d["obs2"]
    n = len(act)
    n_act = len(BETAS)
    updates = a.updates or n // 2
    cfg = dict(algo=a.algo, dataset=os.path.basename(a.dataset)[:-4], workload=a.workload, pool=[], op=a.op, seed=a.seed,
               n_transitions=n, decisions=n * a.M, updates=updates, batch=a.batch, lr=a.lr, gamma=a.gamma, hidden=a.hidden,
               M=a.M, acts=list(range(n_act)), drop=[], eval_stochastic=0, betas=list(BETAS),
               reward_scale=a.reward_scale, reward_shift=float(rew.mean()), target_rho=a.target_rho,
               cql_alpha=a.cql_alpha, iql_tau=a.iql_tau, iql_beta=a.iql_beta, iql_clip=a.iql_clip,
               bcq_threshold=a.bcq_threshold, bcq_lambda=a.bcq_lambda)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    agent = build_offline(cfg, N_RULE_FEAT)
    rng = np.random.default_rng(a.seed + 1234)
    t = torch.from_numpy
    val_seeds = [9_000 + a.seed, 9_500 + a.seed]
    tlog = open(os.path.join(run_dir, "train_log.csv"), "w", newline="")
    tw = csv.writer(tlog)
    keys = ["loss", "td", "penalty", "v_loss", "pi_loss", "g_loss", "weight_mean"]
    dkeys = ["q_data", "q_in", "q_out", "pred_value", "ood_greedy", "rare_greedy"]
    tw.writerow(["update"] + keys + dkeys + ["wall_s"])
    elog = open(os.path.join(run_dir, "eval_log.csv"), "w", newline="")
    ew = csv.writer(elog)
    ew.writerow(["episode", "decisions", "eval_waf", "wall_s"])     # same columns as the online runs; episode = update
    best_val, best_up = float("inf"), 0
    best_path = os.path.join(run_dir, "best.pt")
    t0 = time.time()
    acc = {k: [] for k in keys}
    log_every = max(updates // 50, 1)
    for up in range(1, updates + 1):
        idx = rng.integers(0, n, size=a.batch)
        info = agent.update(t(obs[idx]), t(act[idx]), t(rew[idx]), t(obs2[idx]))
        for k, v in info.items():
            acc[k].append(v)
        if up % log_every == 0 or up == updates:
            dg = diagnose(agent, obs, act, n_act)
            tw.writerow([up] + [round(float(np.mean(acc[k])), 6) if acc[k] else "" for k in keys] +
                        [dg.get(k, "") if dg.get(k) is not None else "" for k in dkeys] + [round(time.time() - t0, 1)])
            tlog.flush()
            acc = {k: [] for k in keys}
        if up % a.eval_every == 0 or up == updates:
            val = float(np.mean(evaluate(agent, cfg, a.workload, val_seeds, warm=2.0, meas=2.0)))
            ew.writerow([up, up, round(val, 5), round(time.time() - t0, 1)])
            elog.flush()
            if val < best_val:
                best_val, best_up = val, up
                torch.save(agent.state_dict(), best_path)
    wall = time.time() - t0
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    seeds = [int(x) for x in a.final_eval_seeds.split(",")]
    rec = []
    final = {a.workload: evaluate(agent, cfg, a.workload, seeds, record=rec)}
    choices_final = [round(float(x), 4) for x in np.mean(rec, axis=0)]
    off = diagnose(agent, obs, act, n_act)
    cnt = support(obs, act, n_act)
    off.update(data_action_share=[round(float((act == k).mean()), 4) for k in range(n_act)],
               data_support=cnt.tolist(), data_mean_reward=round(float(rew.mean()), 5))
    if best_up == updates:                      # the last policy is the selected one: same policy, same test runs
        best, choices = final, {a.workload: choices_final}
    else:
        agent.load_state_dict(torch.load(best_path, weights_only=False))
        rec = []
        best = {a.workload: evaluate(agent, cfg, a.workload, seeds, record=rec)}
        choices = {a.workload: [round(float(x), 4) for x in np.mean(rec, axis=0)]}
    done = dict(exp_id=a.exp_id, train_wall_s=round(wall, 1), decisions=n * a.M, updates=updates, best_update=best_up,
                final_waf=final, best_waf=best, best_val=round(best_val, 5), best_ep=best_up, val_seeds=val_seeds,
                eval_seeds=seeds, choices_best=choices, choices_final={a.workload: choices_final}, betas=list(BETAS),
                eval_mode="argmax", offline=off)
    json.dump(done, open(os.path.join(run_dir, "done.json"), "w"), indent=2)
    print(f"{a.exp_id}: done in {wall:.0f}s  final={round(float(np.mean(final[a.workload])), 4)}"
          f"  best={round(float(np.mean(best[a.workload])), 4)} (update {best_up})  ood_greedy={off['ood_greedy']}")


if __name__ == "__main__":
    main()
