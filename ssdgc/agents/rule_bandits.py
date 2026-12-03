"""Bandit learners on the same rule-choosing problem — written from scratch (lecture week 5).

The arms are the K rules (beta); one pull = M garbage collections with that rule; the payoff of a pull is
    x = 1 - (mean valid-page ratio of the M victims)   in [0, 1]      (= reward + 1).

Stateless bandits (they never look at the device):
    BanditEpsGreedy — Q table of sample means; with probability epsilon a uniformly random arm
    BanditUCB       — argmax  Q(a) + sqrt(2 log t / N(a));  every arm once first
    BanditThompson  — Beta(alpha, beta) per arm; a payoff in [0, 1] is turned into a win with probability x
Contextual bandit (looks at the same 11-number observation as the RL agents, but has no notion of a next state):
    LinUCB          — one ridge regression per arm,  argmax  theta_a . x + alpha * sqrt(x' A_a^-1 x)

None of them has a discount factor: each estimates the *immediate* payoff of an arm.  Compared with the RL
agents (gamma = 0.9) they measure what the state and the long-horizon credit add on this problem.
`act(obs, greedy=True)` is the frozen policy used for validation and testing (no exploration, no update).
"""
from __future__ import annotations

import numpy as np


class _Bandit:
    def __init__(self, n_act, seed, rng_offset):
        self.n_act = n_act
        self.rng = np.random.default_rng(seed + rng_offset)
        self.count = np.zeros(n_act)
        self.sum = np.zeros(n_act)
        self.steps = self.updates = 0
        self.last_loss = float("nan")
        self.diag = {}

    def q(self):
        return self.sum / np.maximum(self.count, 1.0)

    def observe(self, o, a, r, o2, done, truncated=False):
        self.update(o, int(a), 1.0 + float(r))
        self.steps += 1
        self.updates += 1

    def update(self, o, a, x):
        self.count[a] += 1.0
        self.sum[a] += x

    def state_dict(self):
        return {"count": self.count.copy(), "sum": self.sum.copy(), "steps": self.steps, "updates": self.updates}

    def load_state_dict(self, sd):
        self.count, self.sum = sd["count"].copy(), sd["sum"].copy()
        self.steps, self.updates = sd.get("steps", 0), sd.get("updates", 0)


class BanditEpsGreedy(_Bandit):
    def __init__(self, n_feat, n_act, epsilon=0.1, seed=0, **_):
        super().__init__(n_act, seed, 51)
        self.name, self.eps = "bandit-eps", epsilon

    def act(self, obs, greedy=False):
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(self.n_act))
        return int(np.argmax(self.q()))


class BanditUCB(_Bandit):
    def __init__(self, n_feat, n_act, seed=0, **_):
        super().__init__(n_act, seed, 53)
        self.name = "bandit-ucb"

    def act(self, obs, greedy=False):
        if greedy:
            return int(np.argmax(self.q()))
        if self.count.min() == 0:                           # pull every arm once first
            return int(np.argmin(self.count))
        t = self.count.sum()
        return int(np.argmax(self.q() + np.sqrt(2.0 * np.log(t) / self.count)))


class BanditThompson(_Bandit):
    def __init__(self, n_feat, n_act, seed=0, **_):
        super().__init__(n_act, seed, 57)
        self.name = "bandit-ts"
        self.alpha = np.ones(n_act)
        self.beta = np.ones(n_act)

    def act(self, obs, greedy=False):
        if greedy:
            return int(np.argmax(self.alpha / (self.alpha + self.beta)))
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def update(self, o, a, x):
        super().update(o, a, x)
        if self.rng.random() < x:                           # a payoff in [0, 1] counts as a win with probability x
            self.alpha[a] += 1.0
        else:
            self.beta[a] += 1.0

    def state_dict(self):
        return dict(super().state_dict(), alpha=self.alpha.copy(), beta=self.beta.copy())

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.alpha, self.beta = sd["alpha"].copy(), sd["beta"].copy()


class LinUCB(_Bandit):
    """Disjoint linear model (Li et al., 2010): payoff of arm a is modelled as theta_a . [obs, 1]."""

    def __init__(self, n_feat, n_act, alpha=1.0, ridge=1.0, centre=0.0, seed=0, **_):
        super().__init__(n_act, seed, 59)
        self.name, self.alpha, self.centre = "linucb", alpha, centre
        d = n_feat + 1
        self.Ainv = np.stack([np.eye(d) / ridge for _ in range(n_act)])
        self.b = np.zeros((n_act, d))

    @staticmethod
    def _x(obs):
        return np.append(np.asarray(obs, dtype=np.float64), 1.0)

    def act(self, obs, greedy=False):
        x = self._x(obs)
        theta = np.einsum("aij,aj->ai", self.Ainv, self.b)
        p = theta @ x
        if not greedy:
            p = p + self.alpha * np.sqrt(np.einsum("i,aij,j->a", x, self.Ainv, x))
        return int(np.argmax(p))

    def update(self, o, a, x):
        super().update(o, a, x)
        z = self._x(o)
        Az = self.Ainv[a] @ z
        self.Ainv[a] -= np.outer(Az, Az) / (1.0 + z @ Az)   # Sherman-Morrison: (A + z z')^-1
        self.b[a] += (x - self.centre) * z

    def state_dict(self):
        return dict(super().state_dict(), Ainv=self.Ainv.copy(), b=self.b.copy(), centre=self.centre)

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.Ainv, self.b, self.centre = sd["Ainv"].copy(), sd["b"].copy(), sd.get("centre", self.centre)
