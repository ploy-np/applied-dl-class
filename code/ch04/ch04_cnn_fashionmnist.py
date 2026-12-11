"""A small CNN on FashionMNIST, compared with an MLP on the same pixels.

What:     trains (1) a small CNN with a global-average-pooling head and (2) an
          MLP of about the same training cost, on FashionMNIST, then tests both
          on the normal test set and on test images shifted sideways by a few
          pixels. Also prints the CNN's parameter count, its receptive field,
          and the flatten size of a Flatten+Linear head found by a dummy
          forward pass.
Book:     Sec. 4.4 (Listing 4.1, Table 4.3, Fig. 4.9); Eq. (4.4) parameter
          count; Eq. (4.6) receptive field; Sec. 4.2 (equivariance vs invariance).
Run:      python ch04_cnn_fashionmnist.py
          (downloads FashionMNIST into ./data on the first run; weights cached in ./_cache)
Output:   parameter counts, per-epoch validation accuracy, test accuracy and
          the shifted-test table; writes _cache/ch04_cnn.pt and _cache/ch04_results.json.
Runtime:  about 5 minutes on a laptop CPU (5 epochs each).
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"                   # FashionMNIST is downloaded here on the first run
CACHE = HERE / "_cache"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
torch.manual_seed(0)


# --- 1. Data --------------------------------------------------------------------
# ToTensor gives (C, H, W) = (1, 28, 28) in [0, 1]; then standardise.
# PITFALL: un-normalised inputs train slower; use the TRAINING-set mean/std.
MEAN, STD = 0.2860, 0.3530
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


def loaders(batch_size=128):
    full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    train, val = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(0))
    return (DataLoader(train, batch_size, shuffle=True),
            DataLoader(val, 1000), DataLoader(test, 1000))


# --- 2. Models ------------------------------------------------------------------
def block(c_in, c_out):
    """3x3 'same' conv -> BatchNorm (Chapter 3) -> ReLU; keeps H and W."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),   # (N,c_in,H,W) -> (N,c_out,H,W)
                         nn.BatchNorm2d(c_out), nn.ReLU())


class SmallCNN(nn.Module):
    """conv-conv-pool twice, then global average pooling and one linear layer."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 32), block(32, 32),                  # (N,1,28,28) -> (N,32,28,28)
            nn.MaxPool2d(2),                              # -> (N,32,14,14)
            block(32, 64), block(64, 64),                 # -> (N,64,14,14)
            nn.MaxPool2d(2),                              # -> (N,64,7,7): the maps A^k for Grad-CAM
        )
        self.fc = nn.Linear(64, n_classes)                # the CAM weights w_k^c, Eq. (4.9)

    def forward(self, x):
        A = self.features(x)                              # A: (N,64,7,7)
        g = A.mean(dim=(2, 3))                            # GAP: (N,64,7,7) -> (N,64), Eq. (4.8)
        return self.fc(g)                                 # logits y^c: (N,10), no softmax


def mlp():
    return nn.Sequential(nn.Flatten(),                   # (N,1,28,28) -> (N,784)
                         nn.Linear(784, 256), nn.ReLU(),
                         nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, 10))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# --- 3. Training (the Chapter 2-3 loop) ------------------------------------------
def accuracy(model, loader, shift=0):
    model.eval()                                          # eval mode for inference
    correct = total = 0
    with torch.no_grad():                                 # no graph needed at test time
        for x, y in loader:
            if shift:
                # shift right by `shift` pixels, filling with the background value
                bg = (0 - MEAN) / STD
                x = torch.roll(x, shifts=shift, dims=3)   # x: (N,1,28,28), columns move right
                x[..., :shift] = bg                       # what rolled in from the edge is background
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def train(model, epochs, name):
    tr, va, _ = loaders()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    # warmup + cosine schedule (Chapter 3); OneCycleLR anneals with cosine by default
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * len(tr))
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad()                               # gradients accumulate otherwise
            loss = F.cross_entropy(model(x), y)           # PITFALL: logits in, not softmax output
            loss.backward()
            opt.step()
            sched.step()                                  # the schedule steps once per batch
        print(f"[{name}] epoch {ep + 1}: val acc {accuracy(model, va):.4f}")
    return model


def receptive_field(layers):
    """Eq. (4.6): r_l = r_{l-1} + (f_l - 1) * j_{l-1};  j_l = j_{l-1} * s_l."""
    r, j = 1, 1
    for f, s in layers:
        r, j = r + (f - 1) * j, j * s
    return r


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    cnn, net = SmallCNN(), mlp()
    print(f"SmallCNN parameters: {n_params(cnn):,}   MLP parameters: {n_params(net):,}")
    for name, m in cnn.named_modules():
        if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            print(f"   {name:<12} {n_params(m):>7,}")
    # conv3 conv3 pool2 conv3 conv3 pool2 -> receptive field of one cell of A^k
    rf = receptive_field([(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2)])
    print(f"receptive field of one cell of the last feature map: {rf}x{rf} pixels")

    # The flatten size for a Flatten+Linear head, found by a dummy forward pass
    with torch.no_grad():
        n_flat = cnn.features(torch.zeros(1, 1, 28, 28)).flatten(1).shape[1]  # (1,64,7,7) -> (1,3136)
    print(f"flatten size after the conv blocks: {n_flat}")

    epochs = 5
    cnn = train(cnn, epochs, "cnn")
    net = train(net, epochs, "mlp")
    _, _, te = loaders()
    res = {"params_cnn": n_params(cnn), "params_mlp": n_params(net), "rf": rf, "n_flat": n_flat,
           "epochs": epochs, "shift": {}}
    for s in (0, 1, 2, 3, 4):
        a_c, a_m = accuracy(cnn, te, s), accuracy(net, te, s)
        res["shift"][s] = {"cnn": a_c, "mlp": a_m}
        print(f"test accuracy, images shifted {s} px: CNN {a_c:.4f}  MLP {a_m:.4f}")
    torch.save(cnn.state_dict(), CACHE / "ch04_cnn.pt")
    (CACHE / "ch04_results.json").write_text(json.dumps(res, indent=1))
    print("saved", CACHE / "ch04_cnn.pt")
