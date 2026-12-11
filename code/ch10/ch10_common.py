"""Shared helpers for the Chapter 10 experiments.

What:     the IMDb split of Chapters 7-8 (via ch07_data.load_splits: official
          25k/25k split, stratified 10% validation, duplicates removed), the
          fixed 1,000-review test subset on which every Chapter 10 model is also
          scored (prompting a 1.5B LLM on all 24,893 test reviews would take
          hours on a laptop), the device choice, and JSON caching.
Book:     Sec. 10.1, 10.3, 10.4 and Table 10.1 (the sentiment thread: fine-tuned
          encoder vs prompting).
Run:      imported by ch10_imdb_encoder.py and ch10_imdb_prompting.py;
          `python ch10_common.py` prints the split sizes.
Runtime:  < 5 s.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch

from ch07_data import load_splits

HERE = Path(__file__).resolve().parent
CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)
SUBSET = 1000          # test reviews scored by every model (500 per class)


def device():
    """Apple-silicon GPU if present, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def raw(text):
    """Remove the HTML line breaks, keep case and punctuation (pretrained
    tokenizers have their own normalisation)."""
    return re.sub(r"<br\s*/?>", " ", text).strip()


def imdb():
    """dict split -> (list of texts, np.array of labels 0 = neg, 1 = pos)."""
    splits, _ = load_splits()
    return {k: ([raw(t) for t in x], np.asarray(y)) for k, (x, y) in splits.items()}


def subset_index(y_test, n=SUBSET, seed=0):
    """A stratified random subset of the test set: n/2 negative, n/2 positive."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(y_test == c), n // 2, replace=False)
                          for c in (0, 1)])
    return np.sort(idx)


def save(name, obj):
    (CACHE / name).write_text(json.dumps(obj, indent=1))


def load(name):
    p = CACHE / name
    return json.loads(p.read_text()) if p.exists() else None


if __name__ == "__main__":
    d = imdb()
    for k, (x, y) in d.items():
        print(f"{k:5}: {len(x):6,} reviews, {int(y.sum()):6,} positive")
    print("subset:", len(subset_index(d["test"][1])))
