"""The offline learners against numbers worked out separately (python -m tests.test_offline).

Each learner reports the parts of its loss; here the same quantities are recomputed with NumPy from the networks'
outputs before the update, on a tiny hand-made batch, and the candidate rule of BCQ and the "outside the log"
bookkeeping are checked on cases small enough to do on paper.
"""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from ssdgc.agents.rule_offline import OfflineBC, OfflineBCQ, OfflineCQL, OfflineIQL  # noqa: E402
from make_rule_dataset import Logger  # noqa: E402
from train_offline import diagnose, support  # noqa: E402

N_FEAT, N_ACT, GAMMA = 11, 4, 0.9


def batch(n=6, seed=0):
    rng = np.random.default_rng(seed)
    o = rng.normal(size=(n, N_FEAT)).astype(np.float32)
    o2 = rng.normal(size=(n, N_FEAT)).astype(np.float32)
    a = rng.integers(0, N_ACT, size=n)
    r = rng.normal(scale=0.1, size=n).astype(np.float32)
    return o, a, r, o2


def logsumexp(x):
    m = x.max(1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(1, keepdims=True)))[:, 0]


def test_bc_loss():
    o, a, r, o2 = batch()
    ag = OfflineBC(N_FEAT, N_ACT, seed=1)
    with torch.no_grad():
        logits = ag.pi(torch.from_numpy(o)).numpy()
    want = float(np.mean(logsumexp(logits) - logits[np.arange(len(a)), a]))      # -mean log pi(a | s)
    got = ag.update(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(o2))["loss"]
    assert abs(got - want) < 1e-5, (got, want)


def test_cql_loss():
    o, a, r, o2 = batch()
    ag = OfflineCQL(N_FEAT, N_ACT, alpha=1.0, gamma=GAMMA, reward_scale=10.0, reward_shift=0.02, seed=2)
    with torch.no_grad():
        q = ag.q(torch.from_numpy(o)).numpy()
        qt2 = ag.qt(torch.from_numpy(o2)).numpy()
    qa = q[np.arange(len(a)), a]
    y = (r - 0.02) * 10.0 + GAMMA * qt2.max(1)                     # the max over all four actions
    td = float(np.mean((y - qa) ** 2))
    pen = float(np.mean(logsumexp(q) - qa))                        # soft maximum minus the logged action
    info = ag.update(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(o2))
    assert abs(info["td"] - td) < 1e-4 and abs(info["penalty"] - pen) < 1e-5, (info, td, pen)
    assert abs(info["loss"] - (td + pen)) < 1e-4
    assert pen >= 0.0                                              # log-sum-exp is never below any single entry


def test_iql_losses():
    o, a, r, o2 = batch()
    ag = OfflineIQL(N_FEAT, N_ACT, expectile=0.7, beta=3.0, clip=100.0, gamma=GAMMA, seed=3)
    with torch.no_grad():
        qt = ag.qt(torch.from_numpy(o)).numpy()[np.arange(len(a)), a]
        v = ag.v(torch.from_numpy(o)).numpy()[:, 0]
        v2 = ag.v(torch.from_numpy(o2)).numpy()[:, 0]
        q = ag.q(torch.from_numpy(o)).numpy()[np.arange(len(a)), a]
    u = qt - v
    loss_v = float(np.mean(np.where(u < 0, 0.3, 0.7) * u ** 2))    # |tau - 1(u < 0)| u^2 with tau = 0.7
    loss_q = float(np.mean((r + GAMMA * v2 - q) ** 2))             # no max over actions
    w = float(np.mean(np.minimum(np.exp(3.0 * u), 100.0)))
    info = ag.update(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(o2))
    assert abs(info["v_loss"] - loss_v) < 1e-5 and abs(info["td"] - loss_q) < 1e-5 and abs(info["weight_mean"] - w) < 1e-4


def test_expectile_by_hand():
    # u = (+1, -1), tau = 0.7: weights 0.7 and 0.3 -> loss (0.7 * 1 + 0.3 * 1) / 2 = 0.5; with tau = 0.5 it is 0.5 * mean u^2
    u = torch.tensor([1.0, -1.0])
    assert abs(float((torch.abs(0.7 - (u < 0).float()) * u ** 2).mean()) - 0.5) < 1e-7
    u = torch.tensor([2.0, -1.0])
    assert abs(float((torch.abs(0.7 - (u < 0).float()) * u ** 2).mean()) - (0.7 * 4 + 0.3 * 1) / 2) < 1e-7


def test_bcq_candidates():
    ag = OfflineBCQ(N_FEAT, N_ACT, threshold=0.3, lam=0.75, seed=4)
    last = ag.g[-1]
    with torch.no_grad():                                           # make G(a | s) = (0.6, 0.3, 0.09, 0.01) for every s
        for p in ag.g.parameters():
            p.zero_()
        last.bias.copy_(torch.log(torch.tensor([0.6, 0.3, 0.09, 0.01])))
    o = torch.zeros(3, N_FEAT)
    assert ag._cand(o).tolist() == [[True, True, False, False]] * 3            # ratios 1, 0.5, 0.15, 0.017 against 0.3
    with torch.no_grad():                                           # a Q that prefers the excluded action 3
        for p in ag.q1.parameters():
            p.zero_()
        ag.q1[-1].bias.copy_(torch.tensor([0.0, 1.0, 2.0, 5.0]))
    assert ag.greedy_batch(o.numpy()).tolist() == [1, 1, 1]         # the best action among the candidates only


def test_bcq_target_stays_inside():
    o, a, r, o2 = batch()
    ag = OfflineBCQ(N_FEAT, N_ACT, threshold=0.3, lam=0.75, gamma=GAMMA, seed=5)
    with torch.no_grad():
        q1 = ag.q1t(torch.from_numpy(o2)).numpy()
        q2 = ag.q2t(torch.from_numpy(o2)).numpy()
        cand = ag._cand(torch.from_numpy(o2)).numpy()
        qa1 = ag.q1(torch.from_numpy(o)).numpy()[np.arange(len(a)), a]
        qa2 = ag.q2(torch.from_numpy(o)).numpy()[np.arange(len(a)), a]
    mix = 0.75 * np.minimum(q1, q2) + 0.25 * np.maximum(q1, q2)
    y = r + GAMMA * np.where(cand, mix, -np.inf).max(1)
    want = float(np.mean((y - qa1) ** 2) + np.mean((y - qa2) ** 2))
    got = ag.update(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(o2))["loss"]
    assert abs(got - want) < 1e-4, (got, want)


def test_soft_target():
    ag = OfflineCQL(N_FEAT, N_ACT, target_rho=0.005, seed=6)
    before = copy.deepcopy(ag.qt.state_dict())
    o, a, r, o2 = batch()
    ag.update(torch.from_numpy(o), torch.from_numpy(a), torch.from_numpy(r), torch.from_numpy(o2))
    for k, w in ag.qt.state_dict().items():                         # theta' <- 0.995 theta' + 0.005 theta
        assert torch.allclose(w, 0.995 * before[k] + 0.005 * ag.q.state_dict()[k], atol=1e-6)


def test_support_and_outside():
    # four states: previous rule 0, 0, 2, 2 (one-hot in obs[7:11]); the log took 2 after 0 and 0 after 2
    obs = np.zeros((4, N_FEAT), dtype=np.float32)
    for i, p in enumerate([0, 0, 2, 2]):
        obs[i, 7 + p] = 1.0
    act = np.array([2, 2, 0, 0])
    c = support(obs, act, N_ACT)
    assert c[0].tolist() == [0, 0, 2, 0] and c[2].tolist() == [2, 0, 0, 0] and c.sum() == 4

    class Fixed:                                                    # a "learner" that always answers action 2
        def greedy_batch(self, o):
            return np.full(len(o), 2)

        def q_all(self, o):
            return np.tile(np.array([[0.1, 0.4, 0.2, 0.3]], dtype=np.float32), (len(o), 1))
    d = diagnose(Fixed(), obs, act, N_ACT)
    assert d["ood_greedy"] == 0.5                                   # after rule 2 the log never took action 2
    assert abs(d["q_in"] - np.mean([0.2, 0.2, 0.1, 0.1])) < 1e-4    # Q of the logged pairs (reported to 5 decimals)
    assert abs(d["q_out"] - np.mean([0.1, 0.4, 0.3] * 2 + [0.4, 0.2, 0.3] * 2)) < 1e-4
    assert abs(d["pred_value"] - 0.2) < 1e-4                        # Q of the action the learner takes


def test_logging_policies():
    alt = Logger("alt", 0)
    assert [alt.act() for _ in range(6)] == [0, 2, 0, 2, 0, 2]      # beta 0 <-> 1 = indices 0 and 2
    rnd = Logger("rand", 0)
    seen = {rnd.act() for _ in range(400)}
    assert seen == {0, 1, 2, 3}
    mix = Logger("mix", 0)
    subs = {mix.new_episode() for _ in range(400)}
    assert subs == set(range(7))                                    # every one of the seven rule policies is drawn


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
