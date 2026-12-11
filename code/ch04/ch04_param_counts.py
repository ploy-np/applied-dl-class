"""Parameter counts, output shapes and multiply-adds of the classic CNNs.

What:     builds LeNet-5 (original and "LeNet-style"), AlexNet (as in the 2012
          paper, with and without its two-GPU grouping) and VGG-16 in PyTorch,
          prints a shape/parameter table per layer, and checks the totals
          against the formulas of the chapter and against torchvision.
Book:     Sec. 4.2 (Eq. 4.2 output size, Eq. 4.4 parameter count, Eq. 4.5
          multiply-adds), Sec. 4.3 (Tables 4.1-4.2, LeNet/AlexNet/VGG),
          Sec. 4.4 (the flatten size found by a dummy forward pass).
Run:      python ch04_param_counts.py
Output:   one table per network, then "all N checks passed".
Runtime:  about 5 s on CPU (no training, no downloads: weights=None).
"""
import torch
from torch import nn
from torchvision import models

checks = 0


def check(name, computed, expected):
    global checks
    assert computed == expected, f"{name}: computed {computed}, book says {expected}"
    checks += 1
    print(f"ok  {name}: {computed:,}")


def out_size(n, f, p=0, s=1):
    """Eq. (4.2): number of positions of an f-wide window on n + 2p pixels, stride s."""
    return (n + 2 * p - f) // s + 1


def conv_params(f, c_in, k, groups=1):
    """Eq. (4.4): each of the k filters has f*f*(c_in/groups) weights and one bias."""
    return (f * f * c_in // groups + 1) * k


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def layer_table(model, x, title):
    """Run a dummy forward pass and print shape, #params and multiply-adds per layer.

    x: (1, C, H, W). Multiply-adds (MACs) of a conv = H_out * W_out * K * (f*f*C_in/groups),
    Eq. (4.5); of a linear layer = in_features * out_features.
    """
    print(f"\n{title}\n{'layer':<28}{'output (C, H, W)':<20}{'params':>12}{'MACs':>16}")
    total_p, total_macs = 0, 0
    for name, layer in model.named_children():
        x = layer(x)  # x: (1, C, H, W) -> next shape, or (1, F) after Flatten
        p = n_params(layer)
        macs = 0
        if isinstance(layer, nn.Conv2d):
            kh, kw = layer.kernel_size
            macs = x.shape[2] * x.shape[3] * layer.out_channels * kh * kw * layer.in_channels // layer.groups
        elif isinstance(layer, nn.Linear):
            macs = layer.in_features * layer.out_features
        total_p, total_macs = total_p + p, total_macs + macs
        if p or isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.Flatten)):
            print(f"{name + " " + type(layer).__name__:<28}{str(tuple(x.shape[1:])):<20}{p:>12,}{macs:>16,}")
    print(f"{'total':<48}{total_p:>12,}{total_macs:>16,}")
    return x, total_p, total_macs


# --- 1. Output-size formula, Eq. (4.2) ------------------------------------------
check("6x6, f=3, p=0, s=1", out_size(6, 3), 4)
check("6x6, f=3, p=1, s=1 ('same')", out_size(6, 3, p=1), 6)
check("7x7, f=3, p=0, s=2", out_size(7, 3, s=2), 3)
check("AlexNet C1: 227, f=11, s=4", out_size(227, 11, s=4), 55)
check("AlexNet C1 with the paper's 224: floor(213/4)+1", out_size(224, 11, s=4), 54)
check("waste photo 224, f=7, p=3, s=2", out_size(224, 7, p=3, s=2), 112)

# --- 2. LeNet-style network of the source table (RGB 32x32 input) --------------
# PITFALL: CONV2 sees 6 input channels, so each filter has 5*5*6 weights: 2,416, not 416.
lenet_style = nn.Sequential(
    nn.Conv2d(3, 6, 5), nn.ReLU(), nn.MaxPool2d(2),        # (3,32,32) -> (6,28,28) -> (6,14,14)
    nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),       # -> (16,10,10) -> (16,5,5)
    nn.Flatten(),                                          # -> (400,)
    nn.Linear(400, 120), nn.ReLU(),
    nn.Linear(120, 84), nn.ReLU(),
    nn.Linear(84, 10),                                     # logits; softmax lives in the loss
)
_, p, _ = layer_table(lenet_style, torch.zeros(1, 3, 32, 32), "LeNet-style (3x32x32 input)")
check("CONV1 (5*5*3+1)*6", conv_params(5, 3, 6), 456)
check("CONV2 (5*5*6+1)*16", conv_params(5, 6, 16), 2416)
check("FC3 400*120+120", 400 * 120 + 120, 48120)
check("FC4 120*84+84", 120 * 84 + 84, 10164)
check("FC5 84*10+10", 84 * 10 + 10, 850)
check("LeNet-style total", p, 456 + 2416 + 48120 + 10164 + 850)
check("LeNet-style total (value)", p, 62006)

# --- 3. The original LeNet-5 (LeCun et al., 1998), counted by hand ---------------
# C3 is only partly connected: 6 maps see 3 S2 maps, 9 see 4, 1 sees all 6.
# S2/S4 subsampling has a trainable coefficient and bias per map. The RBF
# output units have fixed (hand-designed) parameters, so they are not trainable.
c1 = conv_params(5, 1, 6)                                   # 156
s2 = 2 * 6                                                  # 12
c3 = 6 * (25 * 3 + 1) + 9 * (25 * 4 + 1) + 1 * (25 * 6 + 1)  # 1,516
s4 = 2 * 16                                                 # 32
c5 = conv_params(5, 16, 120)                                # 48,120
f6 = 120 * 84 + 84                                          # 10,164
check("LeNet-5 C3 (partial connections)", c3, 1516)
check("LeNet-5 trainable total", c1 + s2 + c3 + s4 + c5 + f6, 60000)

# --- 4. AlexNet as in the paper (227x227 input; two GPUs = groups=2) ---------------
def alexnet(groups):
    g = groups
    return nn.Sequential(
        nn.Conv2d(3, 96, 11, stride=4), nn.ReLU(),                 # C1: (96,55,55)
        nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=2.0),     # LRN: no parameters
        nn.MaxPool2d(3, stride=2),                                 # S2: (96,27,27), overlapping pooling
        nn.Conv2d(96, 256, 5, padding=2, groups=g), nn.ReLU(),     # C3: (256,27,27)
        nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=2.0),
        nn.MaxPool2d(3, stride=2),                                 # S4: (256,13,13)
        nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),              # C5: (384,13,13), sees both GPUs
        nn.Conv2d(384, 384, 3, padding=1, groups=g), nn.ReLU(),    # C6: (384,13,13)
        nn.Conv2d(384, 256, 3, padding=1, groups=g), nn.ReLU(),    # C7: (256,13,13)
        nn.MaxPool2d(3, stride=2),                                 # S8: (256,6,6)
        nn.Flatten(),                                              # -> (9216,)
        nn.Dropout(0.5), nn.Linear(9216, 4096), nn.ReLU(),         # F9
        nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(),         # F10
        nn.Linear(4096, 1000),                                     # out: 1000 logits
    )


x, p_alex1, mac_alex1 = layer_table(alexnet(1), torch.zeros(1, 3, 227, 227), "AlexNet, one tower (227x227)")
check("AlexNet one-tower params", p_alex1, 62378344)
check("AlexNet flatten size 256*6*6", 256 * 6 * 6, 9216)
_, p_alex2, mac_alex2 = layer_table(alexnet(2), torch.zeros(1, 3, 227, 227), "AlexNet, two GPUs (groups=2)")
check("AlexNet two-GPU params (the paper's '60 million')", p_alex2, 60965224)
fc_share = (9216 * 4096 + 4096 + 4096 * 4096 + 4096 + 4096 * 1000 + 1000) / p_alex2
print(f"     share of AlexNet parameters in F9-out: {fc_share:.1%}")
check("AlexNet FC share (per mille)", round(1000 * fc_share), 962)
tv_alex = n_params(models.alexnet(weights=None))
check("torchvision alexnet (a later 64-192-384-256-256 variant)", tv_alex, 61100840)
print(f"     AlexNet MACs: one tower {mac_alex1/1e9:.2f} G, two GPUs {mac_alex2/1e9:.2f} G")

# --- 5. VGG-16 (configuration D) ------------------------------------------------
cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
layers, c_in = [], 3
for v in cfg:
    if v == "M":
        layers.append(nn.MaxPool2d(2))                     # halves H and W, no parameters
    else:
        layers += [nn.Conv2d(c_in, v, 3, padding=1), nn.ReLU()]  # 'same' 3x3 conv
        c_in = v
vgg = nn.Sequential(*layers, nn.Flatten(),                 # (512,7,7) -> (25088,)
                    nn.Linear(25088, 4096), nn.ReLU(), nn.Dropout(0.5),
                    nn.Linear(4096, 4096), nn.ReLU(), nn.Dropout(0.5),
                    nn.Linear(4096, 1000))
_, p_vgg, mac_vgg = layer_table(vgg, torch.zeros(1, 3, 224, 224), "VGG-16 (224x224)")
tv_vgg = n_params(models.vgg16(weights=None))
check("VGG-16 ours == torchvision vgg16(weights=None)", p_vgg, tv_vgg)
check("VGG-16 params", p_vgg, 138357544)
conv_vgg = sum(n_params(m) for m in vgg if isinstance(m, nn.Conv2d))
check("VGG-16 conv params", conv_vgg, 14714688)
check("VGG-16 first FC 25088*4096+4096", 25088 * 4096 + 4096, 102764544)
print(f"     VGG-16 MACs: {mac_vgg/1e9:.2f} G per 224x224 image")
check("VGG-16 GMACs x100", round(mac_vgg / 1e7), 1547)

# --- 6. Two 3x3 convs vs one 5x5 (C channels in and out, no bias) ------------------
C = 64
check("two 3x3: 18C^2", 2 * 9 * C * C, 73728)
check("one 5x5: 25C^2", 25 * C * C, 102400)

# --- 7. MLP on pixels: first-layer weights grow quadratically in the side n -------
for n in (28, 224, 1000):
    print(f"     n={n:4d}: 3*n*n*1000 = {3 * n * n * 1000:,} weights into 1000 units")
check("1000x1000 RGB -> 1000 units (weights)", 3 * 1000 * 1000 * 1000, 3_000_000_000)

# --- 8. One conv layer: parameters and multiply-adds (Eq. 4.4, 4.5) -----------
check("3x3 conv, 3 -> 10 channels: params", conv_params(3, 3, 10), 280)
check("... MACs on a 32x32 'same' output", 32 * 32 * 10 * 3 * 3 * 3, 276480)

print(f"\nall {checks} checks passed")
