"""Grad-CAM written by hand with a forward hook and a gradient hook.

What:     loads the FashionMNIST CNN of ch04_cnn_fashionmnist.py (trains it
          first if the cache is empty), computes Grad-CAM for a few test
          images, checks that for this GAP + linear head Grad-CAM equals
          ReLU(CAM)/Z, and draws the Grad-CAM figure of the chapter.
Book:     Sec. 4.5 (Listing 4.2, Fig. 4.13); Eq. (4.8) GAP, Eq. (4.9) CAM,
          Eq. (4.10) Grad-CAM weights, Eq. (4.11) Grad-CAM map.
          In practice, the pytorch-grad-cam library does the same for any model.
Run:      python ch04_gradcam.py   (put ch04_cnn_fashionmnist.py in the same folder)
Output:   predicted classes, max |GradCAM - ReLU(CAM)/Z|, and
          ch04-gradcam.png next to this script.
Runtime:  a few seconds (plus about 4 minutes if the model must be trained).
"""
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from torchvision import datasets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ch04_cnn_fashionmnist import CACHE, CLASSES, DATA, SmallCNN, tf  # noqa: E402


def grad_cam(model, layer, x, c=None):
    """Grad-CAM for class c (default: the predicted class).

    x: (N, 1, H, W) -> maps: (N, H, W) in [0, 1], plus the logits (N, K).
    """
    store = {}

    def fwd_hook(module, inp, out):
        store["A"] = out                                  # A: (N, K_maps, h, w), the maps A^k
        out.register_hook(lambda g: store.__setitem__("dA", g))   # dy^c/dA, same shape

    h = layer.register_forward_hook(fwd_hook)
    logits = model(x)                                     # logits: (N, classes)
    h.remove()
    c = logits.argmax(1) if c is None else c              # c: (N,)
    model.zero_grad()
    # y^c is the score BEFORE softmax; sum over the batch so one backward does all images
    logits.gather(1, c[:, None]).sum().backward()
    A, dA = store["A"].detach(), store["dA"]              # both (N, K_maps, h, w)
    alpha = dA.mean(dim=(2, 3), keepdim=True)             # GAP of the gradients: (N, K_maps, 1, 1), Eq. (4.10)
    cam = F.relu((alpha * A).sum(1, keepdim=True))        # weighted sum + ReLU: (N, 1, h, w), Eq. (4.11)
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)  # (N,1,H,W)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)   # scale each map to [0, 1]
    return cam[:, 0], logits.detach(), alpha[:, :, 0, 0], A


if __name__ == "__main__":
    if not (CACHE / "ch04_cnn.pt").exists():
        subprocess.run([sys.executable, str(HERE / "ch04_cnn_fashionmnist.py")], check=True)
    model = SmallCNN()
    model.load_state_dict(torch.load(CACHE / "ch04_cnn.pt", weights_only=True))
    model.eval()                                          # Grad-CAM needs gradients, not train mode

    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    want = [9, 1, 2, 3, 8, 7]                             # one image per class shown in the figure
    picks = []
    for c in want:                                        # first test image of each wanted class
        picks.append(next(i for i in range(len(test)) if test.targets[i] == c))
    x = torch.stack([test[i][0] for i in picks])          # x: (6, 1, 28, 28)
    y = torch.tensor([test[i][1] for i in picks])

    maps, logits, alpha, A = grad_cam(model, model.features, x)
    pred = logits.argmax(1)
    for i, p_, t in zip(picks, pred, y):
        print(f"test image {i:4d}: true {CLASSES[t]:<11} predicted {CLASSES[p_]}")

    # CAM (Eq. 4.9) for the same classes: M_c = sum_k w_k^c A^k, no ReLU
    W = model.fc.weight.detach()                          # W: (10, 64)
    M = torch.einsum("nk,nkhw->nhw", W[pred], A)          # M: (6, 7, 7)
    Z = A.shape[2] * A.shape[3]                           # 49 cells
    check_alpha = (alpha - W[pred] / Z).abs().max().item()
    print(f"max |alpha_k - w_k^c / Z| = {check_alpha:.2e}")   # Grad-CAM weights = CAM weights / Z
    # recompute the un-upsampled Grad-CAM map and compare with ReLU(CAM)/Z
    g7 = F.relu((alpha[:, :, None, None] * A).sum(1))     # (6, 7, 7)
    print(f"max |GradCAM - ReLU(CAM)/Z| = {(g7 - F.relu(M) / Z).abs().max().item():.2e}")
    print(f"cells where CAM < 0 (removed by ReLU in Grad-CAM): {(M < 0).float().mean().item():.0%}")

    # --- Figure: images (top), Grad-CAM overlays (bottom) ----------------------------
    # heatmap = model output -> yellow (theme: white -> PastelYellow -> PastelYellowEdge)
    heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", "#FFE8A3", "#9B8E6A"])
    img = x[:, 0] * 0.3530 + 0.2860                       # undo Normalize for display: (6, 28, 28)
    fig, axes = plt.subplots(2, 6, figsize=(4.567, 1.75))
    for j in range(6):
        axes[0, j].imshow(img[j], cmap="gray_r", vmin=0, vmax=1)
        axes[0, j].set_title(CLASSES[y[j]], fontsize=6.5)
        axes[1, j].imshow(maps[j].detach(), cmap=heat, vmin=0, vmax=1)          # the heatmap
        axes[1, j].imshow(img[j], cmap="gray_r", vmin=0, vmax=1, alpha=0.35)    # faint image on top
        axes[1, j].contour(maps[j].detach(), levels=[0.5], colors="#1A2B4C", linewidths=0.6)
        for r in (0, 1):
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])
            axes[r, j].grid(False)
            for s in axes[r, j].spines.values():
                s.set_visible(False)
    axes[0, 0].set_ylabel("input", fontsize=7)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=7)
    out = HERE / "ch04-gradcam.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)
