"""Actor-critic agents for the rule-choosing formulation — written from scratch (PyTorch tensors only, no RL library).

RuleA2C — lecture week 8: actor pi_theta and critic V_phi.  Every n steps the n-step returns, bootstrapped from
          V_phi at the end of the rollout, give the advantage  A_t = R_t - V_phi(s_t);  one gradient step each:
              actor   theta <- theta + lr * grad log pi(a_t | s_t) * A_t  (+ entropy bonus)
              critic  minimise (R_t - V_phi(s_t)) ** 2
RulePPO — lecture week 9: T steps are collected under pi_old, GAE(gamma, lambda) advantages are computed once,
          then K epochs over the same batch maximise
              E[ min(r_t A_t, clip(r_t, 1 - eps, 1 + eps) A_t) ] - c1 (V_phi(s_t) - V_targ) ** 2 + c2 H[pi(. | s_t)]
          with the probability ratio  r_t = pi_theta(a_t | s_t) / pi_old(a_t | s_t);  the batch is then dropped.

The task is continuing (the device is never refilled), so a rollout never ends in a terminal state: the value of
the last observation always bootstraps (truncation, not termination).  Advantages are normalised per batch — the
reward here is a mean valid-page ratio, a few hundredths around its centre.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .rule_agents import mlp


class _ActorCritic:
    """What A2C and PPO share: the two networks, sampling, and the rollout buffer."""

    def __init__(self, n_feat, n_act, gamma, hidden, reward_shift, seed, rng_offset):
        torch.manual_seed(seed)
        self.pi, self.v = mlp(n_feat, n_act, hidden), mlp(n_feat, 1, max(hidden, 64))
        self.n_act, self.gamma, self.reward_shift = n_act, gamma, reward_shift
        self.rng = np.random.default_rng(seed + rng_offset)
        self.steps = self.updates = 0
        self.last_loss = float("nan")
        self.diag = {}                      # numbers to log next to the return (lecture week 10)
        self._o, self._a, self._r = [], [], []

    @torch.no_grad()
    def probs(self, obs):
        return torch.softmax(self.pi(torch.from_numpy(obs).unsqueeze(0))[0], -1).numpy()

    def act(self, obs, greedy=False):
        p = self.probs(obs)
        if greedy:
            return int(np.argmax(p))
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def observe(self, o, a, r, o2, done, truncated=False):
        self._o.append(o)
        self._a.append(a)
        self._r.append(r - self.reward_shift)
        self.steps += 1
        if len(self._r) >= self.rollout:
            self.learn(o2)
            self._o, self._a, self._r = [], [], []

    def _batch(self):
        return (torch.from_numpy(np.stack(self._o)), torch.tensor(self._a, dtype=torch.int64),
                np.array(self._r, dtype=np.float64))

    def state_dict(self):
        return {"pi": self.pi.state_dict(), "v": self.v.state_dict(), "steps": self.steps, "updates": self.updates,
                "reward_shift": self.reward_shift}

    def load_state_dict(self, sd):
        self.pi.load_state_dict(sd["pi"])
        self.v.load_state_dict(sd["v"])
        self.steps, self.updates = sd.get("steps", 0), sd.get("updates", 0)
        self.reward_shift = sd.get("reward_shift", self.reward_shift)


class RuleA2C(_ActorCritic):
    def __init__(self, n_feat, n_act, gamma=0.9, lr=1e-3, lr_v=1e-3, hidden=64, entropy=0.01, n_step=16,
                 reward_shift=0.0, seed=0, **_):
        super().__init__(n_feat, n_act, gamma, hidden, reward_shift, seed, 41)
        self.name = "rule-a2c"
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=lr)
        self.opt_v = torch.optim.Adam(self.v.parameters(), lr=lr_v)
        self.entropy, self.rollout = entropy, n_step

    def learn(self, last_obs):
        obs, act, rew = self._batch()
        with torch.no_grad():
            run = float(self.v(torch.from_numpy(last_obs).unsqueeze(0))[0, 0])      # bootstrap: V(s_{t+n})
        ret = np.zeros_like(rew)
        for t in range(len(rew) - 1, -1, -1):                                       # n-step returns, backwards
            run = rew[t] + self.gamma * run
            ret[t] = run
        R = torch.from_numpy(ret.astype(np.float32))
        v = self.v(obs).squeeze(-1)
        adv = R - v.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        logp_all = torch.log_softmax(self.pi(obs), -1)
        logp = logp_all.gather(1, act.unsqueeze(1)).squeeze(1)
        ent = -(logp_all.exp() * logp_all).sum(-1).mean()
        loss_pi = -(logp * adv).mean() - self.entropy * ent
        self.opt.zero_grad()
        loss_pi.backward()
        nn.utils.clip_grad_norm_(self.pi.parameters(), 5.0)
        self.opt.step()
        loss_v = ((R - v) ** 2).mean()
        self.opt_v.zero_grad()
        loss_v.backward()
        nn.utils.clip_grad_norm_(self.v.parameters(), 5.0)
        self.opt_v.step()
        self.updates += 1
        self.last_loss = float(loss_pi.item())
        self.diag = {"entropy": float(ent.item()), "value_loss": float(loss_v.item())}


class RulePPO(_ActorCritic):
    def __init__(self, n_feat, n_act, gamma=0.9, lam=0.95, lr=1e-3, hidden=64, entropy=0.01, clip=0.2, epochs=10,
                 rollout=50, minibatch=0, vf_coef=0.5, reward_shift=0.0, seed=0, **_):
        super().__init__(n_feat, n_act, gamma, hidden, reward_shift, seed, 43)
        self.name = "rule-ppo"
        self.opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()), lr=lr)
        self.lam, self.entropy, self.clip, self.epochs = lam, entropy, clip, epochs
        self.rollout, self.minibatch, self.vf_coef = rollout, minibatch, vf_coef

    def learn(self, last_obs):
        obs, act, rew = self._batch()
        n = len(rew)
        with torch.no_grad():                           # everything below is under pi_old / V_old, computed once
            logp_old_all = torch.log_softmax(self.pi(obs), -1)
            logp_old = logp_old_all.gather(1, act.unsqueeze(1)).squeeze(1)
            v_old = self.v(obs).squeeze(-1).numpy().astype(np.float64)
            v_last = float(self.v(torch.from_numpy(last_obs).unsqueeze(0))[0, 0])
        v_next = np.append(v_old[1:], v_last)
        delta = rew + self.gamma * v_next - v_old       # delta_t = r_t + gamma V(s_{t+1}) - V(s_t)
        adv = np.zeros(n)
        run = 0.0
        for t in range(n - 1, -1, -1):                  # GAE: A_t = delta_t + gamma * lambda * A_{t+1}
            run = delta[t] + self.gamma * self.lam * run
            adv[t] = run
        v_targ = torch.from_numpy((adv + v_old).astype(np.float32))                 # lambda-return
        A = torch.from_numpy(adv.astype(np.float32))
        A = (A - A.mean()) / (A.std() + 1e-8)
        mb = self.minibatch if 0 < self.minibatch < n else n
        clipfrac, vloss = [], []
        for _ in range(self.epochs):
            perm = self.rng.permutation(n) if mb < n else np.arange(n)
            for i in range(0, n, mb):
                idx = torch.from_numpy(perm[i:i + mb])
                logp_all = torch.log_softmax(self.pi(obs[idx]), -1)
                logp = logp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(logp - logp_old[idx])
                surr1 = ratio * A[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * A[idx]
                loss_v = ((self.v(obs[idx]).squeeze(-1) - v_targ[idx]) ** 2).mean()
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = -torch.min(surr1, surr2).mean() + self.vf_coef * loss_v - self.entropy * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.v.parameters()), 5.0)
                self.opt.step()
                clipfrac.append(float(((ratio < 1.0 - self.clip) | (ratio > 1.0 + self.clip)).float().mean()))
                vloss.append(float(loss_v.item()))
        with torch.no_grad():
            logp_new_all = torch.log_softmax(self.pi(obs), -1)
            p_old = logp_old_all.exp()
            kl = float((p_old * (logp_old_all - logp_new_all)).sum(-1).mean())
            ent_old = float(-(p_old * logp_old_all).sum(-1).mean())
        self.updates += 1
        self.last_loss = float(loss.item())
        self.diag = {"entropy": ent_old, "kl": kl, "clip_frac": float(np.mean(clipfrac)),
                     "value_loss": float(np.mean(vloss))}
