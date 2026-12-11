"""Zero-shot CLIP on waste photos: the Part II running example, without training.

What:     CLIP ViT-B/32 (Radford et al. 2021; Hugging Face "openai/clip-vit-base-patch32")
          classifies waste photos by comparing each image embedding with the
          embeddings of one text prompt per class (Eq. 10.12). Two datasets:
            trashnet   2,527 studio photos, one item on a white background,
                       6 classes (MIT licence)                 -> the main results
            realwaste  4,752 photos from a landfill sorting line, 9 classes
                       (licence CC BY-NC-SA 4.0 per its README) -> a harder test
          Measured:
            1. zero-shot accuracy for several prompt designs: the bare class
               name, "a photo of {}.", descriptive class names, and an
               ensemble of templates (the mean of their text embeddings);
            2. the PITFALL of skipping L2 normalisation of the text embeddings;
            3. a linear probe (logistic regression on the frozen image
               embeddings) with k labelled photos per class, k = 1..64, against
               the zero-shot line (5 random splits, half the photos held out);
            4. the learned temperature (logit scale) and one row of
               similarities for the figure and Learning Check 10.2.
Book:     Sec. 10.6 (CLIP, zero-shot classification, prompt sensitivity),
          Fig. 10.11, Listing 10.3, Learning Check 10.2, Common Pitfalls.
Run:      python ch10_clip_waste.py
          (downloads openai/clip-vit-base-patch32, ~0.6 GB, on first use)
Data:     not downloaded automatically; put the photos in ./data/<dataset>/<class>/*.jpg:
            ./data/trashnet/       TrashNet, data/dataset-resized.zip from
                                   https://github.com/garythung/trashnet (MIT licence)
            ./data/realwaste-224/  RealWaste, https://archive.ics.uci.edu/dataset/908/realwaste,
                                   resized from 524x524 to 224x224 (CC BY-NC-SA 4.0)
          A missing dataset is skipped.
Output:   accuracy tables; saved to _cache/ch10_clip.json.
Runtime:  ~8 min on a laptop CPU (embedding 7,279 photos), ~3 min on an M1 GPU.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from transformers import CLIPModel, CLIPProcessor

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)
NAME = "openai/clip-vit-base-patch32"
DEV = torch.device(os.environ.get("CH10_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))

# class folder -> (bare name, descriptive name)
SETS = {
    "trashnet": {
        "cardboard": ("cardboard", "a piece of cardboard"),
        "glass": ("glass", "a glass bottle or jar"),
        "metal": ("metal", "a metal can"),
        "paper": ("paper", "a sheet of paper"),
        "plastic": ("plastic", "a plastic bottle or container"),
        "trash": ("trash", "a piece of non-recyclable trash"),
    },
    "realwaste-224": {
        "Cardboard": ("cardboard", "a piece of cardboard"),
        "Food Organics": ("food organics", "food scraps"),
        "Glass": ("glass", "a glass bottle or jar"),
        "Metal": ("metal", "a metal can"),
        "Miscellaneous Trash": ("miscellaneous trash", "a piece of non-recyclable trash"),
        "Paper": ("paper", "a sheet of paper"),
        "Plastic": ("plastic", "a plastic bottle or container"),
        "Textile Trash": ("textile trash", "a piece of fabric or clothing"),
        "Vegetation": ("vegetation", "garden waste such as leaves and branches"),
    },
}
TEMPLATES = ["a photo of {}.", "a photo of {}, a type of waste.", "a close-up photo of {}.",
             "a photo of {} on a conveyor belt.", "a photo of discarded {}.",
             "a low resolution photo of {}.", "a bright photo of {}.", "a photo of some {}."]

model = CLIPModel.from_pretrained(NAME).to(DEV).eval()
proc = CLIPProcessor.from_pretrained(NAME)


@torch.no_grad()
def embed_images(paths, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(DEV)   # (B, 3, 224, 224)
        out.append(model.get_image_features(pixel_values=x).pooler_output.float().cpu())  # (B, 512)
    return torch.cat(out)


@torch.no_grad()
def embed_texts(texts):
    t = proc(text=texts, return_tensors="pt", padding=True).to(DEV)
    return model.get_text_features(**t).pooler_output.float().cpu()                   # (K, 512)


def l2(x):
    return x / x.norm(dim=-1, keepdim=True)


res = {"logit_scale": model.logit_scale.exp().item()}     # 1/tau, learned during pre-training
for ds, classes in SETS.items():
    if not (DATA / ds).is_dir():
        print(f"{ds}: {DATA / ds} not found, skipped (see Data: above)", flush=True)
        continue
    folders = list(classes)
    paths, y = [], []
    for c, f in enumerate(folders):
        fs = sorted((DATA / ds / f).glob("*.jpg"))
        paths += fs
        y += [c] * len(fs)
    y = np.array(y)
    print(f"{ds}: {len(paths)} photos", flush=True)
    I = embed_images(paths)                                # (n, 512), unnormalised
    In = l2(I)                                             # PITFALL: CLIP scores are COSINES
    r = {"n": len(paths), "counts": np.bincount(y).tolist(), "classes": folders, "zero_shot": {}}

    def zs(text_emb, normalise=True):
        T = l2(text_emb) if normalise else text_emb        # (K, 512)
        S = In @ T.T                                       # (n, K) cosine similarities
        pred = S.argmax(1).numpy()
        return float((pred == y).mean()), pred, S

    prompts = {
        "bare name": [classes[f][0] for f in folders],
        "a photo of {}.": [f"a photo of {classes[f][0]}." for f in folders],
        "descriptive": [f"a photo of {classes[f][1]}." for f in folders],
    }
    for k, texts in prompts.items():
        acc, pred, S = zs(embed_texts(texts))
        r["zero_shot"][k] = acc
        if k == "descriptive":
            per = [float((pred[y == c] == c).mean()) for c in range(len(folders))]
            conf = np.zeros((len(folders), len(folders)), int)
            np.add.at(conf, (y, pred), 1)
            r["per_class_descriptive"], r["confusion_descriptive"] = per, conf.tolist()
    # ensemble: average the L2-normalised embeddings of every template, per class
    ens = torch.stack([l2(embed_texts([t.format(classes[f][1]) for f in folders])) for t in TEMPLATES]).mean(0)
    acc, pred, S = zs(ens)
    r["zero_shot"]["ensemble"] = acc
    r["zero_shot"]["descriptive, no L2 norm"] = zs(embed_texts(prompts["descriptive"]), normalise=False)[0]
    # one example row of similarities (cosine x logit scale -> softmax) for the book
    i0 = int(np.flatnonzero(y == folders.index("plastic" if "plastic" in folders else "Plastic"))[0])
    T = l2(embed_texts(prompts["descriptive"]))
    row = (In[i0] @ T.T)
    r["example"] = {"file": str(paths[i0].relative_to(DATA)), "true": folders[y[i0]],
                    "cos": row.tolist(),
                    "p": torch.softmax(res["logit_scale"] * row, -1).tolist()}
    # linear probe with k labelled photos per class (frozen image embeddings)
    probe = {}
    for k in [1, 2, 4, 8, 16, 32, 64]:
        accs = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            test = np.zeros(len(y), bool)
            tr = []
            for c in range(len(folders)):
                idx = rng.permutation(np.flatnonzero(y == c))
                half = len(idx) // 2
                test[idx[:half]] = True                     # half of every class held out
                tr += list(idx[half:half + k])              # k labelled photos per class
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(In[tr].numpy(), y[tr])
            accs.append(clf.score(In[test].numpy(), y[test]))
        probe[k] = [float(np.mean(accs)), float(np.std(accs))]
        print(f"  probe k={k}: {np.mean(accs):.3f} +- {np.std(accs):.3f}", flush=True)
    # zero-shot accuracy on the same held-out halves, for a fair comparison line
    zs_half = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        test = np.zeros(len(y), bool)
        for c in range(len(folders)):
            idx = rng.permutation(np.flatnonzero(y == c))
            test[idx[:len(idx) // 2]] = True
        zs_half.append(float((pred[test] == y[test]).mean()))     # pred = ensemble
    r["probe"], r["zero_shot_heldout_ensemble"] = probe, float(np.mean(zs_half))
    print(ds, json.dumps(r["zero_shot"], indent=1), flush=True)
    res[ds] = r

(CACHE / "ch10_clip.json").write_text(json.dumps(res, indent=1))
print("saved", CACHE / "ch10_clip.json")
