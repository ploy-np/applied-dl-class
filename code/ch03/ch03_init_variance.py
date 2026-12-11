"""Why Xavier/He initialisation keeps the signal alive in a deep network.

What:     (1) checks Var(z) = n Var(w) Var(x), Eq. (3.1), by Monte Carlo;
          (2) pushes 1000 real FashionMNIST validation images through a 20-layer
              ReLU MLP (width 256) under five initialisations and prints the
              spread of the pre-activations z across the images at layers 1, 5, 10, 20
              (the data behind Fig. ch03-init-depth);
          (3) trains that 20-layer MLP for one epoch with plain SGD under each
              initialisation, to show what a dying signal does to learning.
Book:     Sec. 3.1, Eq. (3.1)-(3.3) and Fig. ch03-init-depth.
Run:      python ch03_init_variance.py
Output:   the Monte-Carlo variances, a table of std(z) per layer, and the
          validation accuracy after one epoch for each initialisation.
Runtime:  about 40 s on CPU.
"""
import math

import torch
import torch.nn as nn

from ch03_common import evaluate, load_fashion_mnist, train_epoch

torch.manual_seed(0)

# --- 1. Monte-Carlo check of Eq. (3.1): Var(z) = n Var(w) Var(x) ------------------
n, trials = 784, 20_000
x = torch.randn(trials, n)                         # x: (trials, n), Var(x) = 1 (standardised pixels)
for name, var_w in [("N(0, 1)", 1.0), ("Var(w) = 1/n", 1 / n)]:
    w = torch.randn(trials, n) * math.sqrt(var_w)  # w: (trials, n), a fresh weight row per trial
    z = (w * x).sum(1)                             # z: (trials,), one pre-activation per trial
    print(f"[MC] {name:13s} predicted Var(z) = {n * var_w:7.2f}   measured {z.var().item():7.2f}")

# ReLU halves the second moment of a symmetric z: E[relu(z)^2] = Var(z) / 2 (Eq. 3.3)
z = torch.randn(1_000_000) * 2.0                   # Var(z) = 4
print(f"[MC] E[relu(z)^2] with Var(z) = 4: {torch.relu(z).pow(2).mean().item():.3f} (theory 2.000)")

# --- 2. Signal through 20 layers under five initialisations ----------------------
X_tr, y_tr, X_va, y_va, *_ = load_fashion_mnist()
DEPTH, WIDTH = 20, 256


def init_(lin, scheme):
    """Initialise one nn.Linear in place. fan_in = lin.in_features."""
    n_in, n_out = lin.in_features, lin.out_features
    if scheme == "default":
        lin.reset_parameters()                     # PyTorch: U(-1/sqrt(n_in), 1/sqrt(n_in)), Var = 1/(3 n_in)
        return
    std = {"N(0, 0.01^2)": 0.01,
           "N(0, 0.1^2)": 0.1,
           "Xavier": math.sqrt(2 / (n_in + n_out)),   # Glorot & Bengio (2010), normal version
           "He": math.sqrt(2 / n_in)}[scheme]          # He et al. (2015), Eq. (3.3)
    nn.init.normal_(lin.weight, 0.0, std)
    nn.init.zeros_(lin.bias)                       # zero bias: the variance argument is about w


def deep_mlp(scheme):
    layers, d = [], 784
    for _ in range(DEPTH):
        lin = nn.Linear(d, WIDTH)                  # (N, d) -> (N, 256)
        init_(lin, scheme)
        layers += [lin, nn.ReLU()]
        d = WIDTH
    head = nn.Linear(d, 10)                        # (N, 256) -> (N, 10) logits
    init_(head, scheme)
    return nn.Sequential(*layers, head)


SCHEMES = ["N(0, 0.01^2)", "default", "Xavier", "He", "N(0, 0.1^2)"]


@torch.no_grad()
def z_stds(model, X):
    """Input-driven spread of z^(l) for l = 1..DEPTH: std over the batch, averaged over units.

    Taking the std over EXAMPLES (dim 0) ignores the part of z that is the same for
    every input (e.g. the bias), so it measures how much information about x survives.
    """
    out, h = [], X                                 # h: (N, 784)
    for layer in model:
        h = layer(h)
        if isinstance(layer, nn.Linear) and len(out) < DEPTH:
            out.append(h.std(0).mean().item())     # z^(l): (N, 256) -> std per unit (256,) -> mean
    return out


def depth_profile(seed=0):
    """{scheme: [std z^(1), ..., std z^(20)]} on 1000 validation images (used by the figure script)."""
    torch.manual_seed(seed)
    return {s: z_stds(deep_mlp(s), X_va[:1000]) for s in SCHEMES}


if __name__ == "__main__":
    prof = depth_profile()
    print(f"\n{'init':14s}" + "".join(f"  layer {l:2d}" for l in (1, 5, 10, 20)))
    for s in SCHEMES:
        print(f"{s:14s}" + "".join(f"  {prof[s][l - 1]:8.2e}" for l in (1, 5, 10, 20)))

    # --- 3. One epoch of plain SGD on the 20-layer MLP ---------------------------
    # PITFALL: SGD shows the problem plainly; adaptive optimisers (Adam) partly hide
    # it by rescaling tiny gradients, but the signal is still dead in the forward pass.
    print("\none epoch of SGD (lr 0.01, batch 128) on the 20-layer MLP:")
    for s in SCHEMES:
        torch.manual_seed(0)
        model = deep_mlp(s)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        g = torch.Generator().manual_seed(0)
        train_epoch(model, opt, X_tr, y_tr, batch=128, gen=g)
        va_loss, va_acc = evaluate(model, X_va, y_va)
        print(f"  {s:14s} val loss {va_loss:8.3f}   val acc {va_acc:.3f}")
