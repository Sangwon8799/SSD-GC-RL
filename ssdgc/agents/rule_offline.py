"""Learning the rule choice from a fixed log, without touching the environment — written from scratch
(PyTorch tensors only, no RL library).  Lecture week 11 (imitation) and week 12 (offline RL).

OfflineBC   — behaviour cloning:  max  E_D[ log pi(a | s) ]                      (the reward is never used)
OfflineDQN  — DQN on the frozen log:  y = r + gamma * max_a' Q'(s', a')          (the max asks about actions the
              log may never contain: extrapolation error)
OfflineCQL  — conservative Q-learning (Kumar et al. 2020, discrete, Q-learning form):
                  L = L_DQN + alpha * E_D[ log sum_a' exp Q(s, a') - Q(s, a) ]
OfflineIQL  — implicit Q-learning (Kostrikov et al. 2022): no max over actions anywhere
                  L_V  = E_D[ L2^tau( Q'(s, a) - V(s) ) ],   L2^tau(u) = |tau - 1(u < 0)| * u^2
                  L_Q  = E_D[ ( r + gamma * V(s') - Q(s, a) )^2 ]
                  pi   : max E_D[ min(exp(beta * (Q'(s, a) - V(s))), clip) * log pi(a | s) ]
OfflineBCQ  — batch-constrained Q-learning (Fujimoto et al. 2019) for a handful of discrete actions:
              the generative model is a categorical G(a | s) cloned from the log; the candidates at s are the
              actions with G(a | s) / max_a G(a | s) > threshold (with discrete actions there is nothing to
              perturb, so the perturbation model is left out); two Q networks,
                  y = r + gamma * max_{a' in cand(s')} [ lam * min_j Q'_j(s', a') + (1 - lam) * max_j Q'_j(s', a') ]

Shared: reward r' = (r - shift) * scale with shift = mean reward of the log (no environment needed);
target networks follow slowly, theta' <- (1 - rho) * theta' + rho * theta;  the task is continuing, so every
transition bootstraps.  Each learner offers act(obs, greedy) for evaluation and q_all(obs) for diagnostics.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .rule_agents import mlp


def _soft(target, source, rho):
    with torch.no_grad():
        for pt, p in zip(target.parameters(), source.parameters()):
            pt.lerp_(p, rho)                        # theta' <- (1 - rho) * theta' + rho * theta


class _Offline:
    name = "offline"

    def __init__(self, n_feat, n_act, gamma=0.9, lr=3e-4, hidden=64, reward_scale=1.0, reward_shift=0.0,
                 target_rho=0.005, seed=0):
        torch.manual_seed(seed)
        self.n_feat, self.n_act, self.hidden = n_feat, n_act, hidden
        self.gamma, self.lr, self.scale, self.reward_shift, self.rho = gamma, lr, reward_scale, reward_shift, target_rho
        self.rng = np.random.default_rng(seed + 61)
        self.steps = self.updates = 0
        self.last_loss = float("nan")
        self.nets = {}                              # name -> module, saved in this order

    def _r(self, r):
        return (r - self.reward_shift) * self.scale

    def _opt(self, *mods):
        return torch.optim.Adam([p for m in mods for p in m.parameters()], lr=self.lr, foreach=True)

    def _step(self, opt, loss, *mods):
        """One gradient step.  `loss` may be a sum of losses of separate networks (each term then only reaches
        its own network); the gradient norm is clipped per network."""
        opt.zero_grad()
        loss.backward()
        for m in mods:
            nn.utils.clip_grad_norm_(m.parameters(), 10.0, foreach=True)
        opt.step()

    @torch.no_grad()
    def scores(self, obs):
        """(batch, n_act) numbers whose argmax is the policy; -inf for an action the policy never takes."""
        raise NotImplementedError

    def act(self, obs, greedy=True):
        s = self.scores(torch.from_numpy(obs).unsqueeze(0))[0]
        if greedy:
            return int(torch.argmax(s).item())
        p = torch.softmax(s, -1).numpy().astype(np.float64)
        return int(self.rng.choice(len(p), p=p / p.sum()))

    @torch.no_grad()
    def greedy_batch(self, obs):
        return self.scores(torch.from_numpy(obs)).argmax(1).numpy()

    @torch.no_grad()
    def q_all(self, obs):
        """Q(s, .) in the units of the log's reward (None for a learner without a Q function)."""
        return None

    def state_dict(self):
        """What acting needs: the target networks (names ending in "t") only matter while learning and are left out."""
        return dict({k: m.state_dict() for k, m in self.nets.items() if not k.endswith("t")}, updates=self.updates,
                    reward_shift=self.reward_shift, reward_scale=self.scale)

    def load_state_dict(self, sd):
        for k, m in self.nets.items():
            if k in sd:
                m.load_state_dict(sd[k])
            elif k.endswith("t") and k[:-1] in sd:
                m.load_state_dict(sd[k[:-1]])       # a target network restarts as a copy of its network
        self.updates = sd.get("updates", 0)
        self.reward_shift = sd.get("reward_shift", self.reward_shift)
        self.scale = sd.get("reward_scale", self.scale)


class OfflineBC(_Offline):
    name = "offline-bc"

    def __init__(self, n_feat, n_act, **kw):
        super().__init__(n_feat, n_act, **kw)
        self.pi = mlp(n_feat, n_act, self.hidden)
        self.opt = self._opt(self.pi)
        self.nets = {"pi": self.pi}

    def update(self, o, a, r, o2):
        loss = nn.functional.cross_entropy(self.pi(o), a)          # = -mean log pi(a | s)
        self._step(self.opt, loss, self.pi)
        self.updates += 1
        self.last_loss = float(loss.item())
        return {"loss": self.last_loss}

    @torch.no_grad()
    def scores(self, obs):
        return torch.log_softmax(self.pi(obs), -1)


class OfflineDQN(_Offline):
    """DQN whose replay buffer is the frozen log (alpha = 0); OfflineCQL adds the penalty."""
    name = "offline-dqn"
    alpha = 0.0

    def __init__(self, n_feat, n_act, **kw):
        super().__init__(n_feat, n_act, **kw)
        self.q = mlp(n_feat, n_act, self.hidden)
        self.qt = copy.deepcopy(self.q)
        self.opt = self._opt(self.q)
        self.nets = {"q": self.q, "qt": self.qt}

    def update(self, o, a, r, o2):
        q_all = self.q(o)
        q = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            y = self._r(r) + self.gamma * self.qt(o2).max(1).values            # the max over all actions
        td = ((y - q) ** 2).mean()
        pen = (torch.logsumexp(q_all, 1) - q).mean()                           # soft maximum minus the logged action
        loss = td + self.alpha * pen
        self._step(self.opt, loss, self.q)
        _soft(self.qt, self.q, self.rho)
        self.updates += 1
        self.last_loss = float(loss.item())
        return {"loss": self.last_loss, "td": float(td.item()), "penalty": float(pen.item())}

    @torch.no_grad()
    def scores(self, obs):
        return self.q(obs)

    @torch.no_grad()
    def q_all(self, obs):
        return (self.q(torch.from_numpy(obs)) / self.scale).numpy()


class OfflineCQL(OfflineDQN):
    name = "offline-cql"

    def __init__(self, n_feat, n_act, alpha=1.0, **kw):
        super().__init__(n_feat, n_act, **kw)
        self.alpha = alpha


class OfflineIQL(_Offline):
    name = "offline-iql"

    def __init__(self, n_feat, n_act, expectile=0.7, beta=3.0, clip=100.0, **kw):
        super().__init__(n_feat, n_act, **kw)
        self.tau, self.beta, self.clip = expectile, beta, clip
        self.q = mlp(n_feat, n_act, self.hidden)
        self.qt = copy.deepcopy(self.q)
        self.v = mlp(n_feat, 1, self.hidden)
        self.pi = mlp(n_feat, n_act, self.hidden)
        self.opt = self._opt(self.q, self.v, self.pi)       # three losses, three networks, one Adam
        self.nets = {"q": self.q, "qt": self.qt, "v": self.v, "pi": self.pi}

    def update(self, o, a, r, o2):
        with torch.no_grad():
            q_t = self.qt(o).gather(1, a.unsqueeze(1)).squeeze(1)              # Q'(s, a) of the logged action only
        v = self.v(o).squeeze(1)
        u = q_t - v
        loss_v = (torch.abs(self.tau - (u < 0).float()) * u ** 2).mean()       # expectile regression
        with torch.no_grad():
            y = self._r(r) + self.gamma * self.v(o2).squeeze(1)                # no max over actions
            w = torch.clamp(torch.exp(self.beta * u), max=self.clip)           # exp(beta * (Q' - V)), clipped
        q = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        loss_q = ((y - q) ** 2).mean()
        logp = torch.log_softmax(self.pi(o), -1).gather(1, a.unsqueeze(1)).squeeze(1)
        loss_pi = -(w * logp).mean()                                           # advantage-weighted cloning
        self._step(self.opt, loss_v + loss_q + loss_pi, self.v, self.q, self.pi)
        _soft(self.qt, self.q, self.rho)
        self.updates += 1
        self.last_loss = float(loss_q.item())
        return {"loss": self.last_loss, "td": self.last_loss, "v_loss": float(loss_v.item()),
                "pi_loss": float(loss_pi.item()), "weight_mean": float(w.mean().item())}

    @torch.no_grad()
    def scores(self, obs):
        return torch.log_softmax(self.pi(obs), -1)

    @torch.no_grad()
    def q_all(self, obs):
        return (self.q(torch.from_numpy(obs)) / self.scale).numpy()


class OfflineBCQ(_Offline):
    name = "offline-bcq"

    def __init__(self, n_feat, n_act, threshold=0.3, lam=0.75, **kw):
        super().__init__(n_feat, n_act, **kw)
        self.threshold, self.lam = threshold, lam
        self.g = mlp(n_feat, n_act, self.hidden)                               # generative model G(a | s)
        self.q1, self.q2 = mlp(n_feat, n_act, self.hidden), mlp(n_feat, n_act, self.hidden)
        self.q1t, self.q2t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.opt = self._opt(self.g, self.q1, self.q2)
        self.nets = {"g": self.g, "q1": self.q1, "q2": self.q2, "q1t": self.q1t, "q2t": self.q2t}

    @torch.no_grad()
    def _cand(self, obs):
        """Mask of the candidate actions: those the log plausibly took in this state."""
        p = torch.softmax(self.g(obs), -1)
        return p / p.max(1, keepdim=True).values > self.threshold

    def update(self, o, a, r, o2):
        loss_g = nn.functional.cross_entropy(self.g(o), a)                     # the reward is never seen here
        with torch.no_grad():
            q1, q2 = self.q1t(o2), self.q2t(o2)
            mix = self.lam * torch.min(q1, q2) + (1.0 - self.lam) * torch.max(q1, q2)
            mix = mix.masked_fill(~self._cand(o2), -float("inf"))
            y = self._r(r) + self.gamma * mix.max(1).values                    # the max over the candidates only
        qa1 = self.q1(o).gather(1, a.unsqueeze(1)).squeeze(1)
        qa2 = self.q2(o).gather(1, a.unsqueeze(1)).squeeze(1)
        loss_q = ((y - qa1) ** 2).mean() + ((y - qa2) ** 2).mean()
        self._step(self.opt, loss_g + loss_q, self.g, self.q1, self.q2)
        _soft(self.q1t, self.q1, self.rho)
        _soft(self.q2t, self.q2, self.rho)
        self.updates += 1
        self.last_loss = float(loss_q.item())
        return {"loss": self.last_loss, "td": self.last_loss / 2.0, "g_loss": float(loss_g.item())}

    @torch.no_grad()
    def scores(self, obs):
        return self.q1(obs).masked_fill(~self._cand(obs), -float("inf"))

    @torch.no_grad()
    def q_all(self, obs):
        return (self.q1(torch.from_numpy(obs)) / self.scale).numpy()


OFFLINE = {"bc": OfflineBC, "odqn": OfflineDQN, "cql": OfflineCQL, "iql": OfflineIQL, "bcq": OfflineBCQ}


def build_offline(cfg, n_feat):
    """The learner of a config written by scripts/train_offline.py."""
    kw = dict(gamma=cfg["gamma"], lr=cfg["lr"], hidden=cfg["hidden"], reward_scale=cfg["reward_scale"],
              reward_shift=cfg["reward_shift"], target_rho=cfg["target_rho"], seed=cfg["seed"])
    n_act, algo = len(cfg["acts"]), cfg["algo"]
    if algo == "cql":
        return OfflineCQL(n_feat, n_act, alpha=cfg["cql_alpha"], **kw)
    if algo == "iql":
        return OfflineIQL(n_feat, n_act, expectile=cfg["iql_tau"], beta=cfg["iql_beta"], clip=cfg["iql_clip"], **kw)
    if algo == "bcq":
        return OfflineBCQ(n_feat, n_act, threshold=cfg["bcq_threshold"], lam=cfg["bcq_lambda"], **kw)
    return OFFLINE[algo](n_feat, n_act, **kw)
