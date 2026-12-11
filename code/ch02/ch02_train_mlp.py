"""Train a multilayer perceptron on FashionMNIST: the full PyTorch training loop.

What:     the steps of Sec. 2.4 in one script: data (train/validation split,
          shuffled mini-batches), model (784-512-512-10 MLP with ReLU), loss
          (cross-entropy on logits, Eq. (1.8); its gradient is Eq. (2.7)),
          optimiser (plain mini-batch SGD, Eq. (2.6)), a validation pass after
          every epoch, ONE final test pass, and a single-image prediction.
Book:     Sec. 2.4, Listings 2.2-2.6, Eqs. (2.2), (2.3), (2.6); Fig. ch02-curves
          (drawn by shared/figures-src/ch02_figures.py, which imports train()).
Run:      python ch02_train_mlp.py   (needs torch and torchvision)
Output:   669,706 parameters, 844 iterations per epoch, initial val loss 2.307
          (close to ln 10 = 2.303), then one line per epoch:
            epoch 1 | train loss 0.673 | val loss 0.446 | val acc 83.7%
            ...
            epoch 10 | train loss 0.262 | val loss 0.309 | val acc 88.5%
          then "test loss 0.339 | test acc 87.9%" (once, at the end) and
          'predicted "Ankle boot" (p = 0.975), actual "Ankle boot"'.
Runtime:  about 30 s on a laptop CPU (Apple M-series, 10 epochs).
Data:     FashionMNIST (~30 MB) is downloaded into ./data next to this script on the first run.
"""
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parent / "data"      # downloaded here on the first run (~30 MB)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class MLP(nn.Module):
    """784-512-512-10 multilayer perceptron: Eq. (2.3), the batch form of Eq. (2.2), three times."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()          # (N, 1, 28, 28) -> (N, 784)
        self.layers = nn.Sequential(
            nn.Linear(28 * 28, 512),         # W1: (512, 784), b1: (512,)
            nn.ReLU(),
            nn.Linear(512, 512),             # W2: (512, 512), b2: (512,)
            nn.ReLU(),
            nn.Linear(512, 10),              # W3: (10, 512), b3: (10,)
        )
        # No softmax here: CrossEntropyLoss applies log-softmax itself (Sec. 2.3).

    def forward(self, x):                    # x: (N, 1, 28, 28)
        return self.layers(self.flatten(x))  # logits: (N, 10)


def get_data(batch_size=64, seed=0):
    """Train/validation/test loaders. The test set is NOT used for any decision."""
    full_train = datasets.FashionMNIST(ROOT, train=True, download=True, transform=ToTensor())
    test_set = datasets.FashionMNIST(ROOT, train=False, download=True, transform=ToTensor())
    # 60,000 -> 54,000 train + 6,000 validation, with a fixed seed so the split is reproducible.
    train_set, val_set = random_split(full_train, [54_000, 6_000],
                                      generator=torch.Generator().manual_seed(seed))
    # PITFALL: shuffle=True for training; otherwise every epoch sees the same batches in
    #          the same order (FashionMNIST is not sorted, but many datasets are).
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_set, batch_size=1000)    # no shuffling needed to evaluate
    test_loader = DataLoader(test_set, batch_size=1000)
    return train_loader, val_loader, test_loader, test_set


def evaluate(model, loader, loss_fn):
    """Average loss and accuracy over a whole loader, without building a graph."""
    model.eval()                             # PITFALL: dropout/BatchNorm switch to eval behaviour
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():                    # no graph -> less memory, faster
        for X, y in loader:                  # X: (B, 1, 28, 28), y: (B,)
            logits = model(X)                # logits: (B, 10)
            total_loss += loss_fn(logits, y).item() * len(y)   # loss is a batch MEAN
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train(epochs=10, lr=0.1, batch_size=64, seed=0, verbose=True):
    """Train the MLP; return the model, the per-epoch history and the loaders."""
    torch.manual_seed(seed)                  # same initial weights every run
    train_loader, val_loader, test_loader, test_set = get_data(batch_size, seed)
    model = MLP()
    loss_fn = nn.CrossEntropyLoss()          # PITFALL: expects LOGITS; CE Eq. (1.8), gradient Eq. (2.7)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)   # Eq. (2.6), eta = lr

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    init_loss, _ = evaluate(model, val_loader, loss_fn)
    hist["init_val_loss"] = init_loss
    if verbose:
        print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"iterations per epoch: {len(train_loader)}")
        print(f"initial val loss {init_loss:.3f}  (ln 10 = 2.303)")

    for epoch in range(1, epochs + 1):
        model.train()                        # training behaviour (matters from Ch. 3 on)
        running, seen = 0.0, 0
        for X, y in train_loader:            # one ITERATION per mini-batch
            logits = model(X)                # forward: (B, 1, 28, 28) -> (B, 10)
            loss = loss_fn(logits, y)        # scalar: mean CE over the batch
            optimizer.zero_grad()            # PITFALL: .grad ACCUMULATES unless reset
            loss.backward()                  # backprop: fills p.grad for every parameter
            optimizer.step()                 # the update w <- w - eta * grad, Eq. (2.6)
            running += loss.item() * len(y)
            seen += len(y)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        hist["train_loss"].append(running / seen)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        if verbose:
            print(f"epoch {epoch} | train loss {running / seen:.3f} | "
                  f"val loss {val_loss:.3f} | val acc {100 * val_acc:.1f}%")
    return model, hist, (train_loader, val_loader, test_loader, test_set, loss_fn)


if __name__ == "__main__":
    model, hist, (_, _, test_loader, test_set, loss_fn) = train()

    # --- Test set: used ONCE, after every decision was made on validation ---------
    test_loss, test_acc = evaluate(model, test_loader, loss_fn)
    print(f"test loss {test_loss:.3f} | test acc {100 * test_acc:.1f}%")

    # --- One prediction ----------------------------------------------------------
    x, y = test_set[0]                       # x: (1, 28, 28) -- NO batch dimension
    # PITFALL: the model expects (N, 1, 28, 28). Without unsqueeze(0), Flatten treats the
    #          channel axis as the batch and the call only works by accident.
    model.eval()
    with torch.no_grad():
        logits = model(x.unsqueeze(0))       # (1, 1, 28, 28) -> (1, 10)
        p = torch.softmax(logits, dim=1)     # probabilities, only for reporting
    k = p.argmax(dim=1).item()
    print(f'predicted "{CLASSES[k]}" (p = {p[0, k]:.3f}), actual "{CLASSES[y]}"')
