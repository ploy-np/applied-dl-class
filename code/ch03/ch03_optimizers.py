"""Momentum, Adam and AdamW from scratch, a warmup + cosine schedule, and a race on FashionMNIST.

What:     (1) momentum as an exponential moving average, Eq. (3.6)-(3.7): the
              numbers of the worked example and the "Your turn";
          (2) Adam's first step with and without bias correction, Eq. (3.9);
          (3) a hand-written Adam step checked against torch.optim.Adam;
          (4) Adam + L2 vs AdamW when the data gradient is zero;
          (5) the warmup + cosine schedule of Eq. (3.10) at a few steps;
          (6) SGD, SGD + momentum, Adam and AdamW + warmup/cosine training the
              784-256-256-10 MLP for 10 epochs (data behind Fig. ch03-optimizers).
Book:     Sec. 3.2, Eq. (3.6)-(3.10), Fig. ch03-optimizers, Listing ch03-adamw.
Run:      python ch03_optimizers.py
Output:   the worked numbers, then one line per optimiser with the final
          training loss and validation accuracy.
Runtime:  about 40 s on CPU.
"""
import math

import torch

from ch03_common import evaluate, load_fashion_mnist, make_mlp, train_epoch

# --- 1. Momentum is an exponential moving average (Eq. 3.6) ----------------------
beta = 0.9


def ema(grads, beta=0.9):
    """v_t = beta v_{t-1} + (1 - beta) g_t, v_0 = 0. Returns [v_1, v_2, ...]."""
    v, out = 0.0, []
    for g in grads:
        v = beta * v + (1 - beta) * g
        out.append(v)
    return out


def warmup_cosine(step, total, warmup, eta_max=1.0, eta_min=0.0):
    """Eq. (3.10): linear warmup to eta_max over `warmup` steps, then cosine decay to eta_min."""
    if step < warmup:
        return eta_max * step / warmup
    progress = (step - warmup) / max(1, total - warmup)          # 0 -> 1 after warmup
    return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * progress))


def make_optimizer(name, model, steps_total):
    """The four contenders of Fig. ch03-optimizers. Returns (optimizer, per-step scheduler or None)."""
    p = model.parameters()
    if name == "SGD":
        return torch.optim.SGD(p, lr=0.05), None
    if name == "SGD + momentum":
        # PyTorch's momentum is v = mu v + g (no 1 - mu): the steady step is lr / (1 - mu) = 10 lr,
        # so with mu = 0.9 we divide lr by 10 to compare like with like.
        return torch.optim.SGD(p, lr=0.005, momentum=0.9), None
    if name == "Adam":
        return torch.optim.Adam(p, lr=1e-3), None
    if name == "AdamW + warmup/cosine":
        opt = torch.optim.AdamW(p, lr=1e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: warmup_cosine(s, steps_total, warmup=steps_total // 20))
        return opt, sched
    raise ValueError(name)


OPTIMIZERS = ["SGD", "SGD + momentum", "Adam", "AdamW + warmup/cosine"]


def race(epochs=10, batch=128, seed=0):
    """Train one MLP per optimiser. Returns {name: dict(train=[...], val_loss=[...], val_acc=[...])}."""
    X_tr, y_tr, X_va, y_va, *_ = load_fashion_mnist()
    steps_total = epochs * math.ceil(len(X_tr) / batch)
    hist = {}
    for name in OPTIMIZERS:
        torch.manual_seed(seed)                     # same initial weights for every optimiser
        g = torch.Generator().manual_seed(seed)     # same mini-batch order for every optimiser
        model = make_mlp()
        opt, sched = make_optimizer(name, model, steps_total)
        h = dict(train=[], val_loss=[], val_acc=[])
        for _ in range(epochs):
            h["train"].append(train_epoch(model, opt, X_tr, y_tr, batch, gen=g, sched=sched))
            vl, va = evaluate(model, X_va, y_va)
            h["val_loss"].append(vl)
            h["val_acc"].append(va)
        hist[name] = h
    return hist


if __name__ == "__main__":
    print("momentum, constant gradient g = 1:", [round(v, 3) for v in ema([1, 1, 1])])
    print("bias-corrected v_t / (1 - 0.9^t):  ",
          [round(v / (1 - beta ** t), 3) for t, v in enumerate(ema([1, 1, 1]), 1)])
    print("momentum, alternating g = +1,-1,+1:", [round(v, 3) for v in ema([1, -1, 1])])
    print(f"effective window 1/(1-beta) = {1 / (1 - beta):.0f} steps; weight of the last 10 steps "
          f"1 - 0.9^10 = {1 - 0.9 ** 10:.3f}; beta = 0.99 -> window {1 / (1 - 0.99):.0f}")

    # --- 2. Adam's first step (Eq. 3.8-3.9) ------------------------------------
    b1, b2, eps, eta = 0.9, 0.999, 1e-8, 1e-3
    for g in (0.5, 0.005):
        m, v = (1 - b1) * g, (1 - b2) * g * g
        m_hat, v_hat = m / (1 - b1), v / (1 - b2)
        print(f"Adam step 1, g = {g}: m = {m:.4g}, v = {v:.4g}, m_hat = {m_hat:.4g}, v_hat = {v_hat:.4g}, "
              f"step = {m_hat / (math.sqrt(v_hat) + eps):.4f} eta; "
              f"without bias correction {m / (math.sqrt(v) + eps):.3f} eta")

    # --- 3. A hand-written Adam step equals torch.optim.Adam -------------------
    torch.manual_seed(0)
    w = torch.randn(5, requires_grad=True)           # w: (5,)
    w_hand = w.detach().clone()
    m = torch.zeros(5)
    v = torch.zeros(5)
    opt = torch.optim.Adam([w], lr=eta, betas=(b1, b2), eps=eps)
    for t in range(1, 4):
        loss = (w ** 4).sum()                       # any differentiable loss
        opt.zero_grad()
        loss.backward()
        g = 4 * w_hand ** 3                         # the same gradient, by hand
        m = b1 * m + (1 - b1) * g                   # Eq. (3.8), first moment (an EMA of g)
        v = b2 * v + (1 - b2) * g * g               # Eq. (3.8), second moment (an EMA of g^2)
        m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
        w_hand -= eta * m_hat / (v_hat.sqrt() + eps)  # Eq. (3.9)
        opt.step()
    print(f"hand Adam vs torch.optim.Adam after 3 steps: max |diff| = {(w.detach() - w_hand).abs().max():.1e}")

    # --- 4. L2 inside Adam is not weight decay ---------------------------------
    # Zero data gradient, so the ONLY force is the regulariser. Adam + L2 divides
    # lam * w by sqrt(v_hat) ~ |lam * w|, so every weight moves by ~eta per step
    # whatever lam is. AdamW multiplies w by (1 - eta * lam) each step.
    for lam in (0.01, 0.1):
        for name in ("Adam + L2", "AdamW"):
            w = torch.ones(1, requires_grad=True)
            Opt = torch.optim.Adam if name == "Adam + L2" else torch.optim.AdamW
            opt = Opt([w], lr=0.01, weight_decay=lam)
            for _ in range(100):
                opt.zero_grad()
                w.grad = torch.zeros(1)             # data gradient = 0
                opt.step()
            print(f"lam = {lam:4}: {name:9s} w after 100 steps (lr 0.01, start 1.0) = {w.item():.4f}")

    # --- 5. Warmup + cosine (Eq. 3.10) -----------------------------------------
    T, Tw = 1000, 100
    print("warmup+cosine, eta_max = 1e-3, T = 1000, T_w = 100:",
          {s: f"{warmup_cosine(s, T, Tw, 1e-3):.2e}" for s in (50, 100, 550, 1000)})

    # --- 6. The race -------------------------------------------------------------
    hist = race()
    for name, h in hist.items():
        print(f"{name:22s} train loss {h['train'][-1]:.3f}   val loss {h['val_loss'][-1]:.3f}   "
              f"val acc {h['val_acc'][-1]:.3f}   (epoch 1 val acc {h['val_acc'][0]:.3f})")
