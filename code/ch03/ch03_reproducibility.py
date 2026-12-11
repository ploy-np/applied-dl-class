"""Seeds, gradient accumulation and mixed precision, checked on the FashionMNIST MLP.

What:     (1) the same seed gives bit-identical training; five different seeds
              give a spread of validation accuracies (mean +- std);
          (2) gradient accumulation: 4 micro-batches of 32 with loss / 4 give the
              same gradient as one batch of 128;
          (3) why fp16 needs loss scaling: a gradient of 1e-8 underflows to 0,
              but 1e-8 * 2^16 survives; bfloat16 has fp32's range;
          (4) one training step under torch.autocast(bfloat16) on the CPU.
Book:     Sec. 3.6 (book only), Listings ch03-accum and ch03-amp.
Run:      python ch03_reproducibility.py
Output:   identical/different checks, the seed spread, the accumulation error,
          the fp16/bf16 numbers and the autocast dtypes.
Runtime:  about 30 s on CPU.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from ch03_common import evaluate, load_fashion_mnist, make_mlp, train_epoch

X_tr, y_tr, X_va, y_va, *_ = load_fashion_mnist()


def seed_everything(seed):
    """Every RNG a training run touches: Python, NumPy, PyTorch (CPU and all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                         # also seeds CUDA devices
    torch.use_deterministic_algorithms(True)        # error out on non-deterministic kernels


def run(seed, epochs=3):
    seed_everything(seed)
    model = make_mlp()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)          # the mini-batch order is random too
    for _ in range(epochs):
        train_epoch(model, opt, X_tr, y_tr, 128, gen=g)
    return model, evaluate(model, X_va, y_va)[1]


# --- 1. Same seed -> same result; different seeds -> a spread ---------------------
m1, acc1 = run(0)
m2, acc2 = run(0)
same = all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters()))
print(f"[seeds] seed 0 twice: identical weights = {same}, val acc {acc1:.4f} and {acc2:.4f}")
accs = [run(s)[1] for s in range(5)]
print(f"[seeds] seeds 0-4, 3 epochs: val acc {[round(a, 4) for a in accs]}; "
      f"mean {np.mean(accs):.4f}, std {np.std(accs, ddof=1):.4f}, range {max(accs) - min(accs):.4f}")
torch.use_deterministic_algorithms(False)

# --- 2. Gradient accumulation ---------------------------------------------------------
torch.manual_seed(0)
model = make_mlp()
xb, yb = X_tr[:128], y_tr[:128]                      # one batch of 128: (128, 784), (128,)
model.zero_grad()
F.cross_entropy(model(xb), yb).backward()            # mean over 128
g_full = [p.grad.clone() for p in model.parameters()]
model.zero_grad()
accum = 4
for k in range(accum):
    sl = slice(32 * k, 32 * (k + 1))                 # micro-batch of 32
    loss = F.cross_entropy(model(xb[sl]), yb[sl]) / accum   # PITFALL: divide, or the gradient is 4x too big
    loss.backward()                                  # .grad ADDS UP across the 4 calls
g_acc = [p.grad for p in model.parameters()]
err = max((a - b).abs().max().item() for a, b in zip(g_full, g_acc))
print(f"[accum] batch 128 vs 4 x 32 accumulated: max |grad difference| = {err:.1e}")

# --- 3. Loss scaling for fp16 ----------------------------------------------------------
g = 1e-8                                             # a typical tiny gradient entry
S = 2.0 ** 16                                        # loss scale
print(f"[fp16] {g:g} in fp16 -> {torch.tensor(g, dtype=torch.float16).item()}; "
      f"scaled by 2^16: {g * S:.3e} -> fp16 {torch.tensor(g * S, dtype=torch.float16).item():.3e}; "
      f"unscaled in fp32: {torch.tensor(g * S, dtype=torch.float16).float().item() / S:.3e}")
print(f"[fp16] fp16 max {torch.finfo(torch.float16).max:.0f}, smallest normal {torch.finfo(torch.float16).tiny:.2e}; "
      f"bf16 max {torch.finfo(torch.bfloat16).max:.2e}, smallest normal {torch.finfo(torch.bfloat16).tiny:.2e}; "
      f"bf16 eps {torch.finfo(torch.bfloat16).eps:.2e} vs fp16 eps {torch.finfo(torch.float16).eps:.2e}")

# --- 4. One step under autocast (bfloat16 on the CPU: no GradScaler needed) ------------
torch.manual_seed(0)
model = make_mlp()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits = model(X_tr[:128])                       # matmuls run in bf16: (128, 10)
    loss = F.cross_entropy(logits, y_tr[:128])       # autocast runs the loss in fp32
opt.zero_grad()
loss.backward()                                      # backward outside autocast
opt.step()
print(f"[amp] logits dtype {logits.dtype}, loss dtype {loss.dtype}, "
      f"weight dtype {model[0].weight.dtype}, weight grad dtype {model[0].weight.grad.dtype}")
