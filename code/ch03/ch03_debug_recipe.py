"""The first three checks of the debugging recipe, run on the FashionMNIST MLP.

What:     (1) the loss at initialisation should be about ln C = ln 10 = 2.303;
              a too-confident output layer (head weights ~ N(0, 1)) breaks the check;
          (2) overfit ONE batch of 32 images: the loss must go to ~0;
              a deliberately broken training step (labels permuted every step)
              cannot do it, which is exactly what the check is for;
          (3) a silent shape bug: (N, 1) - (N,) broadcasts to (N, N);
          (4) where NaN and inf come from: log(0), fp16 overflow, and the stable
              alternative (cross-entropy on logits).
Book:     Sec. 3.4, Listing ch03-sanity, Pitfalls "initial loss far from ln C",
          "not overfitting one batch first", "NaN from log(0) or fp16 overflow".
Run:      python ch03_debug_recipe.py
Output:   the initial losses, the one-batch loss at steps 0/25/50/100/200, the
          shapes of the broadcasting bug and the NaN/inf examples.
Runtime:  < 5 s on CPU.
"""
import math

import torch
import torch.nn.functional as F

from ch03_common import C, load_fashion_mnist, make_mlp

torch.manual_seed(0)
X_tr, y_tr, *_ = load_fashion_mnist()

# --- 1. Loss at initialisation ------------------------------------------------------
# An untrained classifier should be unsure: p ~ 1/C for every class, so CE ~ -ln(1/C) = ln C.
model = make_mlp()
with torch.no_grad():
    logits = model(X_tr[:1000])                     # (1000, 784) -> (1000, 10)
    loss0 = F.cross_entropy(logits, y_tr[:1000]).item()
    print(f"[init] ln C = {math.log(C):.3f}; measured initial loss = {loss0:.3f}")
    print(f"[init] mean max-probability {logits.softmax(1).max(1).values.mean():.3f} (1/C = {1 / C:.3f})")
    # PITFALL: an output layer that starts too confident: head weights drawn from N(0, 1)
    # instead of the default U(+-1/sqrt(256)) (std 0.036), so the logits start far too large.
    torch.nn.init.normal_(model[-1].weight, 0.0, 1.0)
    bad_logits = model(X_tr[:1000])                 # (1000, 10)
    bad = F.cross_entropy(bad_logits, y_tr[:1000]).item()
    print(f"[init] head ~ N(0, 1): logit std {bad_logits.std():.1f}, initial loss = {bad:.2f}"
          f"  <- far from ln C: check the last layer")


# --- 2. Overfit one batch --------------------------------------------------------------
def overfit_one_batch(broken=False, steps=200, seed=0):
    """Train on the SAME 32 images until the loss is ~0. Returns {step: loss}."""
    torch.manual_seed(seed)
    net = make_mlp()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    xb, yb = X_tr[:32], y_tr[:32]                   # xb: (32, 784), yb: (32,)
    record = {}
    for step in range(steps + 1):
        target = yb[torch.randperm(32)] if broken else yb   # broken: labels shuffled every step
        loss = F.cross_entropy(net(xb), target)
        if step in (0, 25, 50, 100, 200):
            record[step] = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    acc = (net(xb).argmax(1) == yb).float().mean().item()
    return record, acc


for broken in (False, True):
    rec, acc = overfit_one_batch(broken)
    tag = "broken (labels shuffled each step)" if broken else "correct pipeline"
    print(f"[one batch] {tag:34s} " + "  ".join(f"step {s}: {l:.4f}" for s, l in rec.items())
          + f"  | batch accuracy {acc:.2f}")

# --- 3. A silent shape bug ---------------------------------------------------------------
y = torch.tensor([1.0, 2.0, 3.0, 4.0])              # targets: (4,)
y_hat = torch.tensor([[1.1], [1.9], [3.2], [3.8]])  # a regression head outputs (4, 1)
diff = y_hat - y                                    # PITFALL: (4, 1) - (4,) broadcasts to (4, 4)
print(f"[shape] (y_hat - y).shape = {tuple(diff.shape)}; buggy MSE = {(diff ** 2).mean():.3f}; "
      f"correct MSE = {((y_hat.squeeze(1) - y) ** 2).mean():.3f}")
print(f"[shape] fix: F.mse_loss(y_hat.squeeze(1), y) = {F.mse_loss(y_hat.squeeze(1), y).item():.3f}")

# --- 4. NaN and inf ------------------------------------------------------------------
z = torch.tensor([[0.0, 120.0]])                    # one example, two logits, true class 0
p = torch.softmax(z, 1)                             # p[0, 0] = e^-120 underflows to 0 in float32
print(f"[nan] softmax gives p_true = {p[0, 0].item()}; -log(p_true) = {(-torch.log(p[0, 0])).item()}")
print(f"[nan] F.cross_entropy on logits = {F.cross_entropy(z, torch.tensor([0])).item():.1f} (log-sum-exp, stable)")
print(f"[nan] 0 * log(0) = {(torch.tensor(0.0) * torch.log(torch.tensor(0.0))).item()}  (e.g. y log p with p = 0)")
h = torch.tensor([300.0], dtype=torch.float16)
print(f"[nan] float16 max = {torch.finfo(torch.float16).max:.0f}; 300^2 in float16 = {(h * h).item()}; "
      f"inf - inf = {(h * h - h * h).item()}")
print(f"[nan] float16 smallest subnormal = {2.0 ** -24:.2e}; 1e-8 in float16 = "
      f"{torch.tensor(1e-8, dtype=torch.float16).item()}")
print(f"[nan] bfloat16 max = {torch.finfo(torch.bfloat16).max:.2e}; 300^2 in bfloat16 = "
      f"{(torch.tensor(300.0, dtype=torch.bfloat16) ** 2).item():.0f}")
