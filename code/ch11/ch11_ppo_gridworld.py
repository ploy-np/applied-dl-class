"""A minimal PPO in plain PyTorch, on a 4x4 grid world (Chapter 11).

What:     an agent starts in the bottom-left corner and must reach the goal in the
          top-right corner (+1, episode ends) without falling into one of the two
          pits (-1, episode ends); every other step gives 0, and an episode is
          cut after 20 steps (Fig. ch11-gridworld). gamma = 0.9, so the best
          return is 0.9^5 = 0.590 (the shortest path has 6 steps). A random
          policy reaches the goal in about 3% of episodes. The policy and the
          critic are small MLPs on a one-hot state; Adam, lr 0.01, entropy bonus
          0.05. Three ways to use the same batches of episodes (16 episodes per
          iteration, 100 iterations, 10 seeds):
            pg       one gradient step per batch on (G - V) log pi: REINFORCE with
                     a learned baseline (an actor-critic), Eq. (11.8)
            ppo      4 epochs of minibatch steps on the CLIPPED ratio objective,
                     epsilon = 0.2, Eq. (11.10)
            noclip   the same 4 epochs on the unclipped ratio objective rho * A
          For each run: success rate (reached the goal) and mean return per
          iteration, and the mean KL(pi_old || pi_new) of one update, which the
          clip keeps small.
Book:     Sec. 11.3 (PPO), Listing ch11-ppo, Fig. ch11-ppo.
Run:      python ch11_ppo_gridworld.py
Output:   _cache/ch11_ppo.json and a printed summary.
Runtime:  ~1 min on a laptop CPU (30 runs).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CACHE = Path(__file__).resolve().parent / "_cache"
CACHE.mkdir(exist_ok=True)
H = W = 4
START, GOAL = (3, 0), (0, 3)
PITS = {(1, 2), (2, 1)}
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]                 # up, down, left, right
GAMMA, T_MAX = 0.9, 20
ENT = 0.05                                                 # entropy bonus: keeps exploring


def step(s, a):
    """Deterministic move; bumping into a wall leaves the agent where it is."""
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    s2 = (min(max(r, 0), H - 1), min(max(c, 0), W - 1))
    if s2 == GOAL:
        return s2, 1.0, True
    if s2 in PITS:
        return s2, -1.0, True
    return s2, 0.0, False


def onehot(s):
    x = torch.zeros(H * W)
    x[s[0] * W + s[1]] = 1.0
    return x                                               # state features: (25,)


def mlp(d_out):
    return nn.Sequential(nn.Linear(H * W, 64), nn.Tanh(), nn.Linear(64, d_out))


def collect(pi, n_episodes):
    """Run n_episodes with the current policy; return a flat batch of steps."""
    S, A, LOGP, G, successes, pits, returns = [], [], [], [], 0, 0, []
    for _ in range(n_episodes):
        s, rewards, done, t = START, [], False, 0
        while not done and t < T_MAX:
            x = onehot(s)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=pi(x))
                a = dist.sample()
            S.append(x); A.append(a); LOGP.append(dist.log_prob(a))   # log pi_old(a|s), kept fixed
            s, r, done = step(s, a.item())
            t += 1
            rewards.append(r)
        g, gs = 0.0, []
        for r in reversed(rewards):                         # return-to-go G_t = r_t + gamma G_{t+1}
            g = r + GAMMA * g
            gs.append(g)
        G += gs[::-1]
        successes += int(s == GOAL)
        pits += int(s in PITS)
        returns.append(gs[-1])                              # G_0 of this episode
    return (torch.stack(S), torch.stack(A), torch.stack(LOGP), torch.tensor(G),
            successes / n_episodes, pits / n_episodes, float(np.mean(returns)))


def ppo_update(pi, v, opt, S, A, logp_old, G, eps=0.2, epochs=4, batch=64):
    """Eq. (11.10). eps=None: no clipping; epochs=1 with one full batch: plain PG."""
    with torch.no_grad():
        adv = G - v(S).squeeze(-1)                          # advantage estimate A = G - V(s): (N,)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)       # normalised, as most PPO code does
        old_probs = torch.softmax(pi(S), -1)                # pi_old(.|s): (N, 4)
    N = len(S)
    for _ in range(epochs):
        for idx in torch.randperm(N).split(batch if epochs > 1 else N):
            logits = pi(S[idx])                             # (B, 4)
            logp = torch.log_softmax(logits, -1).gather(1, A[idx, None]).squeeze(1)
            rho = torch.exp(logp - logp_old[idx])           # pi_theta / pi_old: (B,)
            # PITFALL: logp_old must come from the policy that COLLECTED the data,
            # not from the current one (then rho = 1 always and the clip never acts)
            surr = rho * adv[idx]
            if eps is not None:
                surr = torch.min(surr, torch.clamp(rho, 1 - eps, 1 + eps) * adv[idx])
            entropy = torch.distributions.Categorical(logits=logits).entropy().mean()
            v_loss = ((v(S[idx]).squeeze(-1) - G[idx]) ** 2).mean()   # critic: regress on G
            loss = -surr.mean() + 0.5 * v_loss - ENT * entropy
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():                                   # how far did this update move pi?
        new_logp = torch.log_softmax(pi(S), -1)
        kl = (old_probs * (old_probs.log() - new_logp)).sum(-1).mean().item()
    return kl


def train(method, seed, iters=100, n_episodes=16, lr=1e-2):
    torch.manual_seed(seed)
    pi, v = mlp(4), mlp(1)
    opt = torch.optim.Adam(list(pi.parameters()) + list(v.parameters()), lr=lr)
    cfg = {"pg": dict(eps=None, epochs=1), "ppo": dict(eps=0.2, epochs=4),
           "noclip": dict(eps=None, epochs=4)}[method]
    hist = {"success": [], "pit": [], "return": [], "kl": []}
    for _ in range(iters):
        S, A, LOGP, G, succ, pit, ret = collect(pi, n_episodes)
        hist["kl"].append(ppo_update(pi, v, opt, S, A, LOGP, G, **cfg))
        hist["success"].append(succ)
        hist["pit"].append(pit)
        hist["return"].append(ret)
    return hist


if __name__ == "__main__":
    t0 = time.time()
    out = {"best_return": GAMMA ** 5, "runs": {}}
    for method in ["pg", "ppo", "noclip"]:
        runs = [train(method, s) for s in range(10)]
        out["runs"][method] = runs
        succ = np.array([r["success"] for r in runs])       # (seeds, iters)
        ret = np.array([r["return"] for r in runs])
        kl = np.array([r["kl"] for r in runs])
        first = [int(np.argmax(np.convolve(s, np.ones(5) / 5, "valid") >= 0.9)) + 5
                 if (np.convolve(s, np.ones(5) / 5, "valid") >= 0.9).any() else None for s in succ]
        pit = np.array([r["pit"] for r in runs])
        solved = succ[:, -20:].mean(1) > 0.5                 # seeds that found the goal
        out[method] = {"success_last20": float(succ[:, -20:].mean()), "pit_last20": float(pit[:, -20:].mean()),
                       "pit_first5": float(pit[:, :5].mean()), "solved": int(solved.sum()),
                       "kl_max_solved": float(kl[solved].max()) if solved.any() else None,
                       "kl_max_failed": float(kl[~solved].max()) if (~solved).any() else None,
                       "return_last20": float(ret[:, -20:].mean()),
                       "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                       "iters_to_90": first}
        print(f"{method:7s} success (last 20 iters) {succ[:, -20:].mean():.3f}  return {ret[:, -20:].mean():.3f}"
              f"  KL per update mean {kl.mean():.4f} max {kl.max():.3f}  iters to 90%: {first}\n"
              f"        pits first 5 / last 20 iters {pit[:, :5].mean():.3f} / {pit[:, -20:].mean():.3f}"
              f"  solved {solved.sum()}  max KL solved/failed {out[method]['kl_max_solved']} / {out[method]['kl_max_failed']}")
    out["seconds"] = time.time() - t0
    (CACHE / "ch11_ppo.json").write_text(json.dumps(out))
    print(f"done in {out['seconds']:.0f} s -> _cache/ch11_ppo.json")
