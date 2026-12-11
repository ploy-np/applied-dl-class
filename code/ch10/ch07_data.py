"""Data helpers for Chapter 7: the IMDb movie-review sentiment corpus.

What:     loads the Large Movie Review Dataset (IMDb; 25,000 training and
          25,000 test reviews, labelled negative or positive, plus 50,000
          unlabelled reviews), cleans it (HTML line breaks removed, lower
          case), tokenises it into words (a regular expression that keeps
          punctuation as separate tokens), byte-pair-encoding subwords, or
          characters, removes validation/test reviews that also occur in
          training, builds a vocabulary with <pad> = 0 and <unk> = 1, and turns
          reviews into padded index tensors. make_imbalanced() keeps only 10%
          positives, for the class-weight experiment.
Book:     Sec. 7.1 (tokens, vocabulary), Sec. 7.4 (padding, lengths, class
          weights), the case study (word vs subword vs character tokens).
          Used by every ch07_*.py script.
Run:      python ch07_data.py   (prints stats; downloads IMDb into ./data/imdb on the first run)
Data:     ./data/imdb/{train,test,unsupervised}.jsonl, converted on the first run from the
          Hugging Face copy (stanfordnlp/imdb) of aclImdb_v1,
          https://ai.stanford.edu/~amaas/data/sentiment/ (Maas et al. 2011).
Output:   split sizes, class counts, duplicates removed, token statistics.
Runtime:  ~1 min the first time (tokenising, training BPE), < 5 s from the cache.
"""
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "imdb"              # downloaded here on the first run
CACHE = HERE / "_cache"
CLASSES = ["neg", "pos"]
PAD, UNK = "<pad>", "<unk>"                    # index 0 and 1 in every vocabulary
BPE_VOCAB = 8000                               # subword vocabulary size (case study)
WORD_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]")  # "don't" stays one token; "!" is its own


def _download():
    """First run only: fetch stanfordnlp/imdb (~130 MB) with the Hugging Face
    `datasets` library and write one {"text", "label"} JSON object per line."""
    from datasets import load_dataset
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test", "unsupervised"):
        with (DATA / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in load_dataset("stanfordnlp/imdb", split=name):
                fh.write(json.dumps({"text": r["text"], "label": r["label"]}) + "\n")


def _read(name):
    if not (DATA / f"{name}.jsonl").exists():
        _download()
    rows = [json.loads(line) for line in (DATA / f"{name}.jsonl").open(encoding="utf-8")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def clean(text):
    """Remove the HTML line breaks ('<br /><br />') and lower-case."""
    return re.sub(r"<br\s*/?>", " ", text).lower()


def normalise(text):
    """Key used to detect duplicates: letters and digits only, lower case.
    'Great film!!!' and 'great film' get the same key."""
    return re.sub(r"[\W_]+", "", clean(text))


def tokenize(text, level="word"):
    """Word tokens (regex; punctuation kept as tokens) or characters (spaces dropped)."""
    if level == "char":
        return [c for c in clean(text) if not c.isspace()]
    return WORD_RE.findall(clean(text))


def load_splits(val_frac=0.1, seed=0):
    """Train / validation / test split with cross-split duplicates removed.

    Validation is a stratified 10% of the official training set (whose movies
    are disjoint from the test set's). A validation or test review whose
    normalised text also occurs in training is dropped: otherwise the score
    partly measures memory (the Ch1 leakage pitfall).
    Returns dict split -> (texts, labels) and the number of duplicates removed.
    """
    tr_x, tr_y = _read("train")
    te_x, te_y = _read("test")
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in range(len(CLASSES)):                      # stratified: same class mix
        idx = np.flatnonzero(tr_y == c)
        val_idx += list(rng.choice(idx, size=round(val_frac * len(idx)), replace=False))
    is_val = np.zeros(len(tr_y), bool)
    is_val[val_idx] = True
    train = ([t for t, v in zip(tr_x, is_val) if not v], tr_y[~is_val])
    val = ([t for t, v in zip(tr_x, is_val) if v], tr_y[is_val])
    seen = {normalise(t) for t in train[0]}
    removed = {}
    out = {"train": train}
    for name, (x, y) in [("val", val), ("test", (te_x, te_y))]:
        keep = np.array([normalise(t) not in seen for t in x])
        removed[name] = int((~keep).sum())
        out[name] = ([t for t, k in zip(x, keep) if k], y[keep])
    return out, removed


def unlabelled_texts():
    """The 50,000 unlabelled reviews (no overlap with the labelled ones): word2vec only."""
    return _read("unsupervised")[0]


def _bpe(train_texts):
    """Byte-pair encoding (Sec. 7.1) learned on the TRAINING reviews only."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token=UNK))
    tok.normalizer = normalizers.Sequence([normalizers.Replace(r"<br />", " "), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace()])
    tok.train_from_iterator(train_texts, trainers.BpeTrainer(
        vocab_size=BPE_VOCAB, special_tokens=[PAD, UNK], continuing_subword_prefix="##"))
    return tok


def tokenized_splits(level="word"):
    """load_splits() plus tokens for every review (level = word, bpe or char), cached in _cache/."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"ch07_tokens_{level}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    splits, removed = load_splits()
    if level == "bpe":
        tok = _bpe(splits["train"][0])
        f = lambda texts: [e.tokens for e in tok.encode_batch(texts)]
    else:
        f = lambda texts: [tokenize(t, level) for t in texts]
    data = {s: (f(x), y, x) for s, (x, y) in splits.items()}
    data["removed"] = removed
    path.write_bytes(pickle.dumps(data))
    return data


def make_imbalanced(data, pos_frac=0.1, seed=0):
    """Keep every negative review and only enough positives that they are pos_frac of
    each split (train, val AND test: the test set must look like the data we deploy on).
    Used for the class-weight experiment of Sec. 7.4."""
    rng = np.random.default_rng(seed)
    out = {}
    for s in ["train", "val", "test"]:
        toks, y, x = data[s]
        neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        n_pos = round(len(neg) * pos_frac / (1 - pos_frac))
        keep = np.sort(np.concatenate([neg, rng.choice(pos, n_pos, replace=False)]))
        out[s] = ([toks[i] for i in keep], y[keep], [x[i] for i in keep])
    return out


def build_vocab(token_lists, min_freq=2, max_size=None):
    """Token -> index from TRAINING tokens only. <pad> = 0, <unk> = 1.
    A token seen fewer than min_freq times maps to <unk> (PITFALL: never fit the
    vocabulary on validation or test text, it leaks their words)."""
    counts = Counter(t for toks in token_lists for t in toks if t not in (PAD, UNK))
    words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
    return {w: i for i, w in enumerate([PAD, UNK] + words)}


def encode(token_lists, vocab, max_len=None):
    """Lists of tokens -> padded LongTensor (N, T_max) and lengths (N,).

    Short reviews are padded with index 0 on the right; long ones are cut at
    max_len, keeping the FIRST max_len tokens. An empty review keeps one <unk>
    so that its length is >= 1 (pack_padded_sequence rejects length 0)."""
    unk = vocab[UNK]
    ids = [[vocab.get(t, unk) for t in toks][:max_len] or [unk] for toks in token_lists]
    lengths = torch.tensor([len(s) for s in ids])
    x = torch.zeros(len(ids), int(lengths.max()), dtype=torch.long)   # 0 = <pad>
    for i, s in enumerate(ids):
        x[i, :len(s)] = torch.tensor(s)
    return x, lengths


if __name__ == "__main__":
    for level in ["word", "bpe", "char"]:
        data = tokenized_splits(level)
        print(f"--- {level} tokens; vocabulary (min_freq 2): {len(build_vocab(data['train'][0]))}")
        for s in ["train", "val", "test"]:
            toks, y, _ = data[s]
            lens = np.array([len(t) for t in toks])
            print(f"{s:5s} n={len(y):6d}  classes={np.bincount(y, minlength=2).tolist()}  "
                  f"tokens/review mean={lens.mean():.1f} median={np.median(lens):.0f} "
                  f"p90={np.percentile(lens, 90):.0f} p95={np.percentile(lens, 95):.0f}")
        print("example:", data["train"][0][1][:25])
    print("duplicates removed:", data["removed"])
    imb = make_imbalanced(tokenized_splits("word"))
    print("imbalanced:", {s: np.bincount(imb[s][1]).tolist() for s in ["train", "val", "test"]})
