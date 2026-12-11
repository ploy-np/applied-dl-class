"""A pretrained Transformer encoder on IMDb: frozen features, full fine-tuning, LoRA.

What:     closes the sentiment thread of Chapters 7-8 with a PRETRAINED encoder,
          DistilBERT (Sanh et al. 2019; 66M parameters, distilled from BERT-base),
          on the same split. Three ways to use it:
            features  frozen encoder; one vector per review, either the final
                      vector of [CLS] or the mean over the real tokens; a
                      logistic regression on top (C chosen on validation)
            finetune  every weight trained, plus a new 2-way head (1 epoch)
            lora      LoRA (Eq. 10.9) with r = 8 on W^Q and W^V of every layer;
                      only the adapters and the head are trained (1 epoch)
          Reviews are cut to their first 256 subword tokens.
Book:     Sec. 10.1 (families: [CLS] vs mean pooling, fine-tuning), Sec. 10.4
          (LoRA, Listing 10.2), Table 10.1.
Run:      python ch10_imdb_encoder.py features|finetune|lora
          (downloads distilbert-base-uncased, ~0.26 GB, on first use)
Output:   validation and test accuracy (all 24,893 test reviews and the fixed
          1,000-review subset), trainable parameters, minutes; saved to
          _cache/ch10_imdb_<mode>.json.
Runtime:  on an Apple M1 GPU (MPS): features ~16 min, finetune ~32 min, lora ~25 min.
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from ch10_common import device, imdb, save, subset_index

NAME = "distilbert/distilbert-base-uncased"
MAX_LEN = 256
DEV = device()
torch.manual_seed(0)


def batches(enc, order, bs):
    """Yield padded (ids, mask, positions) batches; `order` sorts by length for speed."""
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        L = max(len(enc[j]) for j in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)       # 0 = [PAD] in this vocabulary
        for r, j in enumerate(idx):
            ids[r, :len(enc[j])] = torch.tensor(enc[j])
        yield ids.to(DEV), (ids != 0).long().to(DEV), idx      # mask: (B, L), 1 = real token


def encode(tok, texts):
    return tok(texts, truncation=True, max_length=MAX_LEN)["input_ids"]   # [CLS] ... [SEP]


@torch.no_grad()
def predict(model, enc, bs=64):
    """Class predictions for every review (inference in float16 autocast)."""
    model.eval()
    order = np.argsort([len(e) for e in enc])
    pred = np.zeros(len(enc), int)
    for ids, mask, idx in batches(enc, order, bs):
        with torch.autocast(DEV.type, dtype=torch.float16):
            pred[idx] = model(input_ids=ids, attention_mask=mask).logits.argmax(-1).cpu().numpy()
    return pred


def run_features(data, tok, res):
    enc_model = AutoModel.from_pretrained(NAME).to(DEV).eval()
    feats = {}
    for split in ["train", "val", "test"]:
        enc = encode(tok, data[split][0])
        order = np.argsort([len(e) for e in enc])
        cls = np.zeros((len(enc), 768), np.float32)
        mean = np.zeros((len(enc), 768), np.float32)
        with torch.no_grad():
            for ids, mask, idx in batches(enc, order, 64):
                with torch.autocast(DEV.type, dtype=torch.float16):
                    H = enc_model(input_ids=ids, attention_mask=mask).last_hidden_state  # (B, L, 768)
                H = H.float()
                cls[idx] = H[:, 0].cpu().numpy()                 # the [CLS] position
                m = mask.unsqueeze(-1).float()                   # (B, L, 1)
                mean[idx] = ((H * m).sum(1) / m.sum(1)).cpu().numpy()   # mean over real tokens
        feats[split] = {"cls": cls, "mean": mean}
        print(split, "encoded", flush=True)
    sub = subset_index(data["test"][1])
    for kind in ["cls", "mean"]:
        best = None
        for C in [0.01, 0.1, 1.0, 10.0]:                          # C chosen on validation
            clf = LogisticRegression(C=C, max_iter=3000).fit(feats["train"][kind], data["train"][1])
            va = clf.score(feats["val"][kind], data["val"][1])
            if best is None or va > best[0]:
                best = (va, C, clf)
        va, C, clf = best
        pred = clf.predict(feats["test"][kind])
        y = data["test"][1]
        res[kind] = {"C": C, "val_acc": va, "test_acc": float((pred == y).mean()),
                     "subset_acc": float((pred[sub] == y[sub]).mean())}
        print(kind, res[kind], flush=True)


def run_train(data, tok, res, lora):
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2)
    if lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q_lin", "v_lin"],
                         modules_to_save=["pre_classifier", "classifier"])   # the new head is trained too
        model = get_peft_model(model, cfg)
    model.to(DEV)
    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res.update({"params_total": n_all, "params_trainable": n_tr})
    print(f"trainable {n_tr:,} of {n_all:,}", flush=True)
    lr = 5e-4 if lora else 2e-5                     # adapters start at 0 and need a larger rate
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    enc = encode(tok, data["train"][0])
    y = torch.tensor(data["train"][1])
    bs = 16
    steps = (len(enc) + bs - 1) // bs
    warm = max(1, int(0.06 * steps))                      # linear warmup, then linear decay (Ch3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    order = np.random.default_rng(0).permutation(len(enc))     # one shuffled epoch
    model.train()
    t0, curve = time.time(), []
    for step, (ids, mask, idx) in enumerate(batches(enc, order, bs)):
        with torch.autocast(DEV.type, dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=mask).logits   # (B, 2)
        loss = F.cross_entropy(logits.float(), y[idx].to(DEV))         # Eq. (10.3) with |V| = 2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        if step % 50 == 0:
            curve.append([step, loss.item()])
            print(f"step {step}/{steps} loss {loss.item():.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
    res["train_minutes"] = (time.time() - t0) / 60
    res["curve"] = curve
    sub = subset_index(data["test"][1])
    for split in ["val", "test"]:
        pred = predict(model, encode(tok, data[split][0]))
        yy = data[split][1]
        res[f"{split}_acc"] = float((pred == yy).mean())
        if split == "test":
            res["subset_acc"] = float((pred[sub] == yy[sub]).mean())
    print({k: v for k, v in res.items() if k != "curve"}, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "features"
    data = imdb()
    tok = AutoTokenizer.from_pretrained(NAME)
    t0 = time.time()
    res = {"mode": mode, "max_len": MAX_LEN, "n_test": len(data["test"][1])}
    if mode == "features":
        run_features(data, tok, res)
    else:
        run_train(data, tok, res, lora=(mode == "lora"))
    res["minutes"] = (time.time() - t0) / 60
    save(f"ch10_imdb_{mode}.json", res)
