"""Autograd reproduces the hand-derived gradients of Chapter 2.

What:     four small demos of PyTorch's reverse-mode automatic differentiation:
            1. the scalar computational graph of Sec. 2.3 (sigmoid hidden unit,
               squared error): autograd vs the chain rule done by hand;
            2. gradients ACCUMULATE: calling backward() twice doubles .grad;
            3. the softmax + cross-entropy gradient dL/dz = p - y, Eq. (2.7);
            4. a finite-difference check of the same scalar graph.
Book:     Sec. 2.3 (both core derivations, Fig. ch02-compgraph), Sec. 2.4 (Listing 2.1).
Run:      python ch02_autograd.py   (needs torch)
Output:   1. L = 0.5701, dL/dw2 = -0.9400, dL/db2 = -1.5102,
             dL/dw1 = -1.4196, dL/db1 = -0.7098  (autograd == hand)
          2. w1.grad after one backward: -1.4196, after two: -2.8392
          3. z.grad = [ 0.659 -0.758  0.099]  ==  p - y
          4. finite differences agree with autograd to about 1e-9
Runtime:  < 1 s on CPU.
"""
import math

import torch

torch.set_default_dtype(torch.float64)       # float64 so the hand values match to 4 decimals

# --- 1. The scalar graph of Sec. 2.3 ------------------------------------------------
# x -> z1 = w1*x + b1 -> h = sigmoid(z1) -> yhat = w2*h + b2 -> L = (yhat - y)^2
x, y = torch.tensor(2.0), torch.tensor(1.0)  # one example (input, target): no gradient needed
w1 = torch.tensor(0.5, requires_grad=True)   # parameters: autograd records every op on them
b1 = torch.tensor(-0.5, requires_grad=True)
w2 = torch.tensor(2.0, requires_grad=True)
b2 = torch.tensor(-1.0, requires_grad=True)

z1 = w1 * x + b1                             # forward pass builds the graph as it runs
h = torch.sigmoid(z1)
yhat = w2 * h + b2
L = (yhat - y) ** 2                          # squared error for N = 1, Eq. (1.3) of Ch. 1
L.backward()                                 # reverse pass: fills .grad of every leaf

# The same gradients by hand, one chain-rule factor at a time (Sec. 2.3).
hv = 1 / (1 + math.exp(-0.5))                # h = sigma(0.5)
dL_dyhat = 2 * (w2.item() * hv + b2.item() - 1.0)
hand = {"w2": dL_dyhat * hv, "b2": dL_dyhat,
        "w1": dL_dyhat * 2.0 * hv * (1 - hv) * 2.0, "b1": dL_dyhat * 2.0 * hv * (1 - hv)}
print(f"1. L = {L.item():.4f}")
for name, p in [("w2", w2), ("b2", b2), ("w1", w1), ("b1", b1)]:
    print(f"   dL/d{name}: autograd {p.grad.item():+.4f}   hand {hand[name]:+.4f}")
    assert abs(p.grad.item() - hand[name]) < 1e-12

# --- 2. Gradients accumulate -----------------------------------------------------------
w1.grad = None                               # start clean
for k in (1, 2):
    L = (w2 * torch.sigmoid(w1 * x + b1) + b2 - y) ** 2
    L.backward()                             # adds to w1.grad; it does NOT overwrite
    print(f"2. w1.grad after {k} backward call(s): {w1.grad.item():+.4f}")
# PITFALL: in a training loop this is why optimizer.zero_grad() runs every iteration.

# --- 3. Softmax + cross-entropy: dL/dz = p - y (Eq. (2.7)) -------------------------
z = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)   # logits: (K,) = (3,)
target = torch.tensor(1)                     # true class: index 1 ("plastic")
loss = torch.nn.functional.cross_entropy(z.unsqueeze(0), target.unsqueeze(0))
loss.backward()                              # unsqueeze: the function wants (N, K) and (N,)
p = torch.softmax(z.detach(), dim=0)
y_onehot = torch.nn.functional.one_hot(target, 3).double()
print("3. z.grad =", z.grad.numpy().round(3), "  p - y =", (p - y_onehot).numpy().round(3))
assert torch.allclose(z.grad, p - y_onehot)

# --- 4. Finite differences: the slow way to the same numbers --------------------------
def loss_of(w1v, b1v, w2v, b2v):
    return (w2v * (1 / (1 + math.exp(-(w1v * 2.0 + b1v)))) + b2v - 1.0) ** 2

theta = [0.5, -0.5, 2.0, -1.0]
eps = 1e-6
for i, name in enumerate(["w1", "b1", "w2", "b2"]):
    up, down = list(theta), list(theta)
    up[i] += eps
    down[i] -= eps
    fd = (loss_of(*up) - loss_of(*down)) / (2 * eps)   # one extra pair of forward passes PER parameter
    print(f"4. dL/d{name}: finite difference {fd:+.6f}   hand {hand[name]:+.6f}")
    assert abs(fd - hand[name]) < 1e-8
