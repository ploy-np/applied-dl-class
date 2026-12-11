"""REINFORCE on a 3-armed bandit, with and without a baseline (Chapter 11).

What:     the course assistant can answer a question in one of three styles
          (arm 1: a one-line answer, arm 2: an answer with a worked example,
          arm 3: a link to the notes). A student then rates the answer helpful
          (reward 1) or not (reward 0); the unknown helpful-rates are
          mu = (0.3, 0.7, 0.5). The policy is a softmax over three logits z, and
          we train it with REINFORCE, one sampled answer per step:
            none       z += eta * r * (y - p)                       Eq. (11.6)
            baseline   z += eta * (r - b) * (y - p), b = running mean of rewards
                                                                    Eq. (11.8)
          and the same two runs with the reward reported on another scale,
          r' = r + 10 (10 = not helpful, 11 = helpful): the best arm doesn't
          change, but without a baseline every update now pushes UP whatever
          was sampled, and learning stalls.
          It also computes, at the uniform policy z = 0, the exact mean and
          variance of the one-sample gradient estimate as a function of the
          baseline b (the mean never moves; the variance is smallest at
          b = E[r] here), and checks them by Monte Carlo.
Book:     Sec. 11.2 (REINFORCE, baseline), Fig. ch11-bandit, Loss Design
          "REINFORCE with a baseline", Learning Check 11.1.
Run:      python ch11_reinforce_bandit.py
Output:   _cache/ch11_bandit.json and a printed summary.
Runtime:  ~10 s on a laptop CPU (2,000 seeds run in parallel as one batch).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

CACHE = Path(__file__).resolve().parent / "_cache"
CACHE.mkdir(exist_ok=True)
MU = torch.tensor([0.3, 0.7, 0.5])          # helpful-rate of each answer style (unknown to the agent)
ETA, STEPS, SEEDS = 0.1, 500, 2000


def run(shift=0.0, use_baseline=False, seed=0):
    """REINFORCE for STEPS steps on SEEDS independent bandits at once.

    Each row of z is one learner. Returns the mean (over learners) probability
    of the best arm and the mean reward (on the 0/1 scale) at every step.
    """
    g = torch.Generator().manual_seed(seed)
    z = torch.zeros(SEEDS, 3, requires_grad=True)            # logits: (S, 3)
    b = torch.zeros(SEEDS)                                   # running-mean baseline: (S,)
    p_best, mean_r = [], []
    for t in range(STEPS):
        logp = torch.log_softmax(z, dim=1)                   # log pi(a): (S, 3)
        a = torch.multinomial(logp.exp().detach(), 1, generator=g).squeeze(1)   # sampled arm: (S,)
        r01 = torch.bernoulli(MU[a], generator=g)            # 0/1 reward: (S,)
        r = r01 + shift                                      # reward on the reported scale
        weight = r - b if use_baseline else r                # (G - b) in Eq. (11.8)
        # REINFORCE "loss": its gradient is -(G - b) * grad log pi(a), Eq. (11.6)
        loss = -(weight * logp[torch.arange(SEEDS), a]).sum()
        loss.backward()                                      # z.grad = -(G - b)(y - p) per row
        with torch.no_grad():
            z -= ETA * z.grad                                # gradient ASCENT on J
            z.grad.zero_()                                   # PITFALL: grads accumulate otherwise
            b += (r - b) / (t + 1)                           # running mean of rewards seen so far
        p_best.append(torch.softmax(z.detach(), 1)[:, 1].mean().item())
        mean_r.append(r01.mean().item())
    pf = torch.softmax(z.detach(), 1)                        # final policies: (S, 3)
    locked = pf.max(1).values > 0.99                         # almost certain of one arm
    return {"p_best": p_best, "mean_reward": mean_r, "locked": locked.float().mean().item(),
            "locked_on_best": (locked & (pf.argmax(1) == 1)).float().mean().item()}


def exact_moments(b, shift=0.0):
    """Mean and total variance of g = (r + shift - b)(y - p) at z = 0 (uniform policy)."""
    p = np.full(3, 1 / 3)
    mu = MU.numpy().astype(float)
    E_g = np.zeros(3)
    E_g2 = 0.0                                               # E[||g||^2]
    for a in range(3):
        y = np.eye(3)[a]
        for r, pr in [(1.0, mu[a]), (0.0, 1 - mu[a])]:
            gvec = (r + shift - b) * (y - p)
            E_g += p[a] * pr * gvec
            E_g2 += p[a] * pr * gvec @ gvec
    return E_g, E_g2 - E_g @ E_g                             # total variance = trace of covariance


def monte_carlo(b, n=200_000, seed=1):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, 3, (n,), generator=g)
    r = torch.bernoulli(MU[a], generator=g)
    G = (r - b)[:, None] * (torch.eye(3)[a] - 1 / 3)         # one-sample gradients: (n, 3)
    return G.mean(0).numpy(), G.var(0).sum().item()


if __name__ == "__main__":
    t0 = time.time()
    torch.manual_seed(0)
    out = {"mu": MU.tolist(), "eta": ETA, "steps": STEPS, "seeds": SEEDS, "runs": {}}
    for name, shift, base in [("none", 0, False), ("baseline", 0, True),
                              ("none_shift10", 10, False), ("baseline_shift10", 10, True)]:
        out["runs"][name] = run(shift, base)
        r = out["runs"][name]
        print(f"{name:17s} P(best arm) at step 100/500: {r['p_best'][99]:.3f} / {r['p_best'][-1]:.3f}"
              f"   mean reward over last 100 steps: {np.mean(r['mean_reward'][-100:]):.3f}"
              f"   locked on one arm: {r['locked']:.3f} (on the best: {r['locked_on_best']:.3f})")
    bs = np.linspace(-1.0, 2.0, 61)
    out["variance_vs_b"] = {"b": bs.tolist(), "var": [exact_moments(b)[1] for b in bs],
                            "mean_norm": [float(np.linalg.norm(exact_moments(b)[0])) for b in bs]}
    for b in [0.0, 0.5]:
        m, v = exact_moments(b)
        mc_m, mc_v = monte_carlo(b)
        out[f"exact_b{b}"] = {"mean": m.tolist(), "var": v, "mc_mean": mc_m.tolist(), "mc_var": mc_v}
        print(f"b = {b}: E[g] = {np.round(m, 4)}, Var = {v:.4f}   (Monte Carlo {np.round(mc_m, 4)}, {mc_v:.4f})")
    m, v = exact_moments(0.0, shift=10.0)
    out["exact_shift10_b0"] = {"mean": m.tolist(), "var": v}
    print(f"shift 10, b = 0: E[g] = {np.round(m, 4)}, Var = {v:.2f}")
    out["seconds"] = time.time() - t0
    (CACHE / "ch11_bandit.json").write_text(json.dumps(out))
    print(f"done in {out['seconds']:.1f} s -> _cache/ch11_bandit.json")
