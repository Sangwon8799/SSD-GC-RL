"""The experiment table as code: writes queues/<name>.json for scripts/run_queue.py.

    python scripts/experiments.py            # writes every queue
Each job = {"id": ..., "args": [...train.py arguments...]}.  IDs are stable, so re-running a
queue skips finished runs (runs/<id>/done.json).
"""
from __future__ import annotations

import json
import os

WORKLOADS = ["uniform", "hc80-20", "hc90-10", "zipf1.0", "shift90-10"]
SEEDS = [0, 1, 2, 3, 4]
DQN_COMMON = ["--lr", "1e-4"]
ALGOS = {  # name -> extra args
    "dqn": ["--algo", "dqn"] + DQN_COMMON,
    "ddqn": ["--algo", "ddqn"] + DQN_COMMON,
    "dueling": ["--algo", "dueling"] + DQN_COMMON,
    "reinforce": ["--algo", "reinforce", "--lr", "3e-4"],
}
MAIN_DECISIONS = 150_000


EVAL = ["--eval-every", "10"]   # validation every 10 episodes = 20k decisions (also the checkpoint choice)


def job(i, args):
    return {"id": i, "args": [str(a) for a in args] + EVAL}


def e2(nstep=1):
    out = []
    for seed in SEEDS:
        for wl in WORKLOADS:
            for name, extra in ALGOS.items():
                ns = ["--nstep", str(nstep)] if (nstep > 1 and name != "reinforce") else []
                out.append(job(f"e2-{name}-{wl}-s{seed}",
                               extra + ns + ["--workload", wl, "--seed", seed, "--decisions", MAIN_DECISIONS]))
    return out


def e3(main="reinforce", grid=None, seeds=(0, 1, 2)):
    """Hyper-parameter comparison on hc90-10: one knob changed at a time from the main setting."""
    base = ALGOS[main]
    out = []
    grid = grid or [("gamma", "0"), ("gamma", "0.9"), ("gamma", "0.999"),
                    ("lr", "1e-4"), ("lr", "1e-3"), ("k", "4"), ("k", "16")]
    for seed in seeds:
        for key, val in grid:
            args = list(base)
            if key == "lr":
                j = args.index("--lr")
                args[j + 1] = val
            else:
                args += [f"--{key}", val]
            out.append(job(f"e3-{main}-{key.replace('-', '')}{val}-hc90-10-s{seed}",
                           args + ["--workload", "hc90-10", "--seed", seed, "--decisions", MAIN_DECISIONS]))
    return out


E3_DDQN = [("gamma", "0.9"), ("gamma", "0.999"), ("lr", "3e-5"), ("lr", "3e-4"), ("target-every", "2000")]


def e4(main="reinforce"):
    base = ALGOS[main]
    out = []
    variants = [("noage", ["--drop", "age"]), ("noinval", ["--drop", "since_inval,inval_rate"]),
                ("noorigin", ["--drop", "gc_origin"]), ("norank", ["--drop", "greedy_rank,cb_rank"]),
                ("greedycand", ["--n-greedy", "8"])]
    for seed in (0, 1, 2):
        for name, extra in variants:
            out.append(job(f"e4-{main}-{name}-hc90-10-s{seed}",
                           base + extra + ["--workload", "hc90-10", "--seed", seed, "--decisions", MAIN_DECISIONS]))
    return out


def e5(main="reinforce"):
    out = []
    for seed in SEEDS:
        out.append(job(f"e5-{main}-pool-s{seed}",
                       ALGOS[main] + ["--workload", "hc90-10", "--pool", ",".join(WORKLOADS), "--seed", seed,
                                      "--decisions", 2 * MAIN_DECISIONS]))
    return out


def e7_victim(main="reinforce"):
    return [job(f"e7-{main}-hc80-20-op28-s{seed}",
                ALGOS[main] + ["--workload", "hc80-20", "--op", "0.28", "--seed", seed, "--decisions", MAIN_DECISIONS])
            for seed in SEEDS]


LAMS = ["300", "1000", "3000", "10000"]


def e6():
    """GC timing (gamma 0.9995 per ms, OP 28 %, hc80-20): tabular Q 2M steps x 4 lambdas x 5 seeds,
    then DQN 1M steps (one update every 8 steps) x 2 lambdas x 5 seeds."""
    out = []
    for lam in LAMS:
        for seed in SEEDS:
            out.append({"id": f"e6-tabq-lam{lam}-s{seed}", "script": "train_timing.py",
                        "args": ["--algo", "tabq", "--lam", lam, "--gamma", "0.9995", "--seed", str(seed),
                                 "--steps", "2000000"]})
    for lam in ("300", "3000"):
        for seed in SEEDS:
            out.append({"id": f"e6-dqn-lam{lam}-s{seed}", "script": "train_timing.py",
                        "args": ["--algo", "dqn", "--lam", lam, "--gamma", "0.9995", "--seed", str(seed),
                                 "--steps", "1000000", "--train-every", "8", "--reward-scale", "1e-5"]})
    return out


REST_WORKLOADS = ("hc90-10", "zipf1.0")   # DQN and Dueling DQN only here (wall-clock; see the page's log 05:35)


# ---- direct block choice, continuing task (the formulation that did not learn well: evidence for section 7)
DIRECT = {
    "reinforce": ["--algo", "reinforce", "--lr", "1e-3", "--episode-len", "500", "--bootstrap", "1",
                  "--eval-stochastic", "1", "--eval-every", "40"],
    "ddqn": ["--algo", "ddqn", "--lr", "1e-4", "--eval-every", "10"],
}


def e2a():
    """One training seed per workload (a diagnostic of the first design, not a main result); hc80-20 gets
    a second seed because the discount-factor comparison (e3a) uses it."""
    out = []
    for seed in (0, 1):
        for wl in (WORKLOADS if seed == 0 else ("hc80-20",)):
            for name, extra in DIRECT.items():
                out.append({"id": f"d2-{name}-g0.999-{wl}-s{seed}",
                            "args": extra + ["--continuing", "1", "--gamma", "0.999", "--workload", wl,
                                             "--seed", str(seed), "--decisions", str(MAIN_DECISIONS)]})
    return out


def e3a():
    out = []
    for seed in (0, 1, 2):
        for name, gammas in (("reinforce", ("0", "0.99")), ("ddqn", ("0.99",))):
            for g in gammas:
                out.append({"id": f"d3-{name}-g{g}-hc80-20-s{seed}",
                            "args": DIRECT[name] + ["--continuing", "1", "--gamma", g, "--workload", "hc80-20",
                                                    "--seed", str(seed), "--decisions", str(MAIN_DECISIONS)]})
    return out


# ---- rule choice (the second formulation): the main experiment from 06:40
RULE_DECISIONS = 400_000
POOL = ",".join(WORKLOADS)


def rjob(i, args):
    return {"id": i, "script": "train_rule.py", "args": [str(a) for a in args]}


def e2b():
    out = []
    for seed in SEEDS:
        for algo in ("dqn", "reinforce"):
            ev = ["--eval-stochastic", "1"] if algo == "reinforce" else []   # a policy-gradient agent's policy is the distribution
            for wl in WORKLOADS:
                out.append(rjob(f"r2-{algo}-{wl}-s{seed}", ["--algo", algo, "--workload", wl, "--seed", seed,
                                                            "--decisions", RULE_DECISIONS] + ev))
            out.append(rjob(f"r2-{algo}-pool-s{seed}", ["--algo", algo, "--workload", WORKLOADS[0], "--pool", POOL,
                                                       "--seed", seed, "--decisions", RULE_DECISIONS] + ev))
    return out


def e3b():
    out = []
    for seed in (0, 1, 2):
        for name, extra in (("gamma0", ["--gamma", "0"]), ("gamma0.5", ["--gamma", "0.5"]), ("gamma0.99", ["--gamma", "0.99"]),
                            ("M16", ["--M", "16", "--episode-len", "200"]), ("M256", ["--M", "256", "--episode-len", "12"])):
            out.append(rjob(f"r3-dqn-{name}-pool-s{seed}", ["--algo", "dqn", "--workload", WORKLOADS[0], "--pool", POOL,
                                                           "--seed", seed, "--decisions", RULE_DECISIONS] + extra))
    # added 09:57 after M16 beat M64: shorter macro steps, and M16 with the horizon in GCs matched to M64 / gamma 0.9
    # (gamma per step 0.9 ** (16 / 64) = 0.974), to separate "smaller action" from "shorter horizon"
    for seed in (0, 1, 2):
        for name, extra in (("M4", ["--M", "4", "--episode-len", "800"]), ("M8", ["--M", "8", "--episode-len", "400"]),
                            ("M16h", ["--M", "16", "--episode-len", "200", "--gamma", "0.974"])):
            out.append(rjob(f"r3-dqn-{name}-pool-s{seed}", ["--algo", "dqn", "--workload", WORKLOADS[0], "--pool", POOL,
                                                           "--seed", seed, "--decisions", RULE_DECISIONS] + extra))
    return out


def e4b():
    out = []
    for seed in (0, 1, 2):
        for name, extra in (("nostate", ["--drop", ",".join(["mean_u", "std_u", "full_frac", "gc_block_frac", "victim_u_last",
                                                              "waf_last", "young_inval_share", "prev_a0", "prev_a1",
                                                              "prev_a2", "prev_a3"])]),
                            ("noudist", ["--drop", "mean_u,std_u,full_frac"]),
                            ("noinval", ["--drop", "young_inval_share"]),
                            ("prevonly", ["--drop", "mean_u,std_u,full_frac,gc_block_frac,victim_u_last,waf_last,young_inval_share"]),
                            ("two-rules", ["--acts", "0,2"])):
            out.append(rjob(f"r4-dqn-{name}-pool-s{seed}", ["--algo", "dqn", "--workload", WORKLOADS[0], "--pool", POOL,
                                                           "--seed", seed, "--decisions", RULE_DECISIONS] + extra))
    return out


def e7b():
    return [rjob(f"r7-dqn-hc80-20-op28-s{seed}", ["--algo", "dqn", "--workload", "hc80-20", "--op", "0.28", "--seed", seed,
                                                  "--decisions", RULE_DECISIONS]) for seed in SEEDS]


# ---- added 2026-12-03: actor-critic agents (lecture weeks 8-9) and bandit learners (week 5) on the rule choice
TUNE_SEEDS = (10, 11)                    # tuning seeds: never used by the main runs (seeds 0-4)
TUNE_WORKLOADS = ("hc90-10", "zipf1.0")
PPO_GRID = [("base", []), ("K3", ["--epochs", "3"]), ("clip0.1", ["--clip", "0.1"]), ("lr3e-4", ["--lr", "3e-4"]),
            ("lam0.9", ["--lam", "0.9"]), ("T250mb50", ["--rollout", "250", "--minibatch", "50"]),
            ("ent0", ["--entropy", "0"])]
A2C_GRID = [("n8", ["--nstep", "8"]), ("n16", ["--nstep", "16"]), ("n32", ["--nstep", "32"])]
PG = ["--eval-stochastic", "1"]          # a policy-gradient agent's policy is the distribution


def e8t():
    """One knob at a time around the lecture / paper setting; the choice is made on the validation WAF only
    (scripts/pick_tuned.py), on two workloads and two tuning seeds."""
    out = []
    for algo, grid in (("ppo", PPO_GRID), ("a2c", A2C_GRID)):
        for name, extra in grid:
            for wl in TUNE_WORKLOADS:
                for seed in TUNE_SEEDS:
                    out.append(rjob(f"r8t-{algo}-{name}-{wl}-s{seed}", ["--algo", algo, "--workload", wl, "--seed", seed,
                                                                         "--decisions", RULE_DECISIONS] + PG + extra))
    return out


def e8(extra_ppo=(), extra_a2c=()):
    """PPO and A2C on the main experiment: 5 workloads x 5 training seeds, same budget and seeds as E2."""
    out = []
    for algo, extra in (("ppo", list(extra_ppo)), ("a2c", list(extra_a2c))):
        for seed in SEEDS:
            for wl in WORKLOADS:
                out.append(rjob(f"r8-{algo}-{wl}-s{seed}", ["--algo", algo, "--workload", wl, "--seed", seed,
                                                            "--decisions", RULE_DECISIONS] + PG + extra))
    return out


def e9():
    """Bandits on the same problem: stateless (eps-greedy, UCB, Thompson), contextual (LinUCB), and the same DQN
    with gamma = 0 (a neural contextual bandit: it sees the state but values only the immediate reward)."""
    out = []
    for algo in ("eps", "ucb", "linucb", "dqn-g0", "ts"):
        for seed in SEEDS:
            for wl in WORKLOADS:
                args = ["--algo", "dqn", "--gamma", "0"] if algo == "dqn-g0" else ["--algo", algo]
                out.append(rjob(f"r9-{algo}-{wl}-s{seed}", args + ["--workload", wl, "--seed", seed,
                                                                   "--decisions", RULE_DECISIONS]))
    return out


# ---- added 2026-12-03 (night): offline RL and imitation on logged rule choices (lecture weeks 11-12)
OFF_DATASETS = ("rand", "alt", "mix")    # logging policies: random rule / fixed alternation / seven rule policies mixed
OFF_ALGOS = ("bc", "odqn", "cql", "iql", "bcq")
OFF_SCALES = ("1", "10", "100", "1000")
OFF_GRID = {algo: [(f"c{c}", ["--reward-scale", c]) for c in OFF_SCALES] for algo in ("cql", "iql")}


def djob(policy, wl, seed):
    return {"id": f"ds-{policy}-{wl}-s{seed}", "script": "make_rule_dataset.py",
            "args": ["--policy", policy, "--workload", wl, "--seed", str(seed), "--decisions", str(RULE_DECISIONS)]}


def e11_datasets():
    """The logs: tuning seeds first (two workloads), then the main seeds (five workloads)."""
    out = [djob(p, wl, s) for s in TUNE_SEEDS for wl in TUNE_WORKLOADS for p in OFF_DATASETS]
    out += [djob(p, wl, s) for s in SEEDS for wl in WORKLOADS for p in OFF_DATASETS]
    return out


def ojob(i, algo, policy, wl, seed, extra=()):
    return {"id": i, "script": "train_offline.py",
            "args": ["--algo", algo, "--dataset", f"datasets/{policy}-{wl}-s{seed}.npz", "--workload", wl,
                     "--seed", str(seed)] + list(extra)}


def e11t():
    """One knob, chosen on the validation WAF of the tuning seeds (scripts/pick_offline.py): the reward scale of
    CQL and IQL.  The lecture's alpha = 1 and beta = 3 belong to rewards of size 1; here a reward is a mean
    valid-page ratio whose differences are a few hundredths, and neither the CQL penalty nor the IQL weight is
    scale-free.  BC has no such knob; the frozen-log DQN and BCQ take the scale chosen for CQL."""
    out = []
    for algo, grid in OFF_GRID.items():
        for name, extra in grid:
            for wl in TUNE_WORKLOADS:
                for seed in TUNE_SEEDS:
                    for p in OFF_DATASETS:
                        out.append(ojob(f"r11t-{algo}-{name}-{p}-{wl}-s{seed}", algo, p, wl, seed, extra))
    return out


def e11(extra=None):
    """Behaviour cloning and four offline learners on three logs: 5 workloads x 5 seeds, the seeds of E2."""
    extra = extra or {}
    out = []
    for seed in SEEDS:
        for wl in WORKLOADS:
            for p in OFF_DATASETS:
                for algo in OFF_ALGOS:
                    out.append(ojob(f"r11-{algo}-{p}-{wl}-s{seed}", algo, p, wl, seed, extra.get(algo, ())))
    return out


def ordered():
    """One queue, most important first: if time runs out, what is finished is still a result."""
    e2_all = e2()
    core = [j for j in e2_all if "-reinforce-" in j["id"] or "-ddqn-" in j["id"]]
    rest = [j for j in e2_all if j not in core and any(f"-{w}-s" in j["id"] for w in REST_WORKLOADS)]
    return core + e4() + e3() + e5() + e7_victim() + e3("ddqn", E3_DDQN) + rest


def main():
    os.makedirs("queues", exist_ok=True)
    q = ordered()
    ids = [j["id"] for j in q]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    json.dump(q, open("queues/main.json", "w"), indent=1)
    json.dump(e6(), open("queues/timing.json", "w"), indent=1)
    rule = e2b() + e7b() + e4b() + e3b()
    json.dump(rule, open("queues/rule.json", "w"), indent=1)
    print("rule", len(rule))
    d = e3a() + e2a()
    json.dump(d, open("queues/direct.json", "w"), indent=1)
    print("direct", len(d))
    json.dump(e8t(), open("queues/tune.json", "w"), indent=1)
    print("tune", len(e8t()))
    if not os.path.exists("queues/class.json"):      # written by scripts/pick_tuned.py once the tuning runs are done
        json.dump(e8() + e9(), open("queues/class.json", "w"), indent=1)
    print("class", len(e8() + e9()))
    json.dump(e11_datasets(), open("queues/offline_data.json", "w"), indent=1)
    json.dump(e11t(), open("queues/offline_tune.json", "w"), indent=1)
    if not os.path.exists("queues/offline.json"):    # written by scripts/pick_offline.py once the tuning runs are done
        json.dump(e11(), open("queues/offline.json", "w"), indent=1)
    print("offline", len(e11_datasets()), len(e11t()), len(e11()))
    from collections import Counter
    print(len(q), dict(Counter(i.split("-")[0] for i in ids)))


if __name__ == "__main__":
    main()
