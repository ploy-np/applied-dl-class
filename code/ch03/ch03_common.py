"""Shared helpers for the Chapter 3 scripts: FashionMNIST tensors, the MLP, one epoch.

What:     loads FashionMNIST from ./data (downloaded on the first run, ~30 MB), splits the official
          training set into 50,000 train + 10,000 validation images, standardises
          with TRAINING statistics only, and builds the 784-256-256-10 ReLU MLP
          used as the running example of Chapter 3 (a Chapter 2-style MLP,
          widened, plus optional BatchNorm and dropout).
Book:     Sec. 3.1-3.6 (every FashionMNIST number in the chapter goes through here).
Run:      python ch03_common.py
Output:   the split sizes, the training mean/std and the MLP's parameter count.
Runtime:  < 2 s on CPU.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path(__file__).resolve().parent / "data"   # downloaded here on the first run (~30 MB)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
C = len(CLASSES)   # number of classes, C = 10


def load_fashion_mnist(n_val=10_000, seed=0):
    """Return standardised tensors (X_tr, y_tr, X_va, y_va, X_te, y_te).

    X_*: (N, 784) float32, y_*: (N,) int64. The test set is returned only so the
    LAST step of a workflow can use it once; tuning scripts never touch it.
    """
    from torchvision.datasets import FashionMNIST
    tr = FashionMNIST(DATA, train=True, download=True)
    te = FashionMNIST(DATA, train=False, download=True)
    X = tr.data.reshape(-1, 784).float() / 255.0          # (60000, 28, 28) -> (60000, 784), pixels in [0, 1]
    y = tr.targets.clone()                                 # (60000,)
    g = torch.Generator().manual_seed(seed)                # fixed split: same images every run
    perm = torch.randperm(len(X), generator=g)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    X_tr, y_tr, X_va, y_va = X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]
    # PITFALL: statistics from the TRAINING split only (Chapter 1's leakage rule).
    mu, sd = X_tr.mean(), X_tr.std()                       # scalars over all train pixels
    X_te = te.data.reshape(-1, 784).float() / 255.0        # (10000, 784)
    std = lambda Z: (Z - mu) / sd                          # every pixel: mean 0, std 1 on train
    return std(X_tr), y_tr, std(X_va), y_va, std(X_te), te.targets.clone(), (float(mu), float(sd))


def make_mlp(hidden=256, depth=2, bn=False, p_drop=0.0, d_in=784, d_out=C):
    """784 -> [Linear -> (BN) -> ReLU -> (Dropout)] x depth -> Linear -> 10 logits."""
    layers, d = [], d_in
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))                # (N, d) -> (N, hidden)
        if bn:
            layers.append(nn.BatchNorm1d(hidden))          # normalise each unit over the batch
        layers.append(nn.ReLU())
        if p_drop > 0:
            layers.append(nn.Dropout(p_drop))              # inverted dropout: active only in train()
        d = hidden
    layers.append(nn.Linear(d, d_out))                     # (N, hidden) -> (N, C) logits, no softmax
    return nn.Sequential(*layers)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate(model, X, y, batch=5000):
    """Mean cross-entropy and accuracy, in eval mode (dropout off, BN running stats)."""
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(X), batch):
        logits = model(X[i:i + batch])                     # (B, C)
        loss += F.cross_entropy(logits, y[i:i + batch], reduction="sum").item()
        correct += (logits.argmax(1) == y[i:i + batch]).sum().item()
    return loss / len(X), correct / len(X)


def train_epoch(model, opt, X, y, batch=128, gen=None, shuffle=True, sched=None, log=None):
    """One pass over (X, y). Returns the mean training loss of the epoch.

    sched: optional per-STEP scheduler; log: optional list that receives every step's loss.
    """
    model.train()
    idx = torch.randperm(len(X), generator=gen) if shuffle else torch.arange(len(X))
    total = 0.0
    for i in range(0, len(X), batch):
        b = idx[i:i + batch]
        loss = F.cross_entropy(model(X[b]), y[b])          # logits (B, C) vs labels (B,)
        opt.zero_grad()                                    # PyTorch ACCUMULATES gradients by default
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        total += loss.item() * len(b)
        if log is not None:
            log.append(loss.item())
    return total / len(X)


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te, (mu, sd) = load_fashion_mnist()
    print(f"train {tuple(X_tr.shape)}  val {tuple(X_va.shape)}  test {tuple(X_te.shape)}")
    print(f"training-pixel mean {mu:.4f}  std {sd:.4f}")
    print(f"MLP 784-256-256-10 parameters: {n_params(make_mlp()):,}")
