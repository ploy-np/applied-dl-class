"""Bias in a masked language model: what fills "This man/woman works as a [MASK]."

What:     asks a pretrained encoder (DistilBERT, Sanh et al. 2019; the same checkpoint
          as ch10_imdb_encoder.py) to fill one masked token in pairs of sentences that
          differ only in the person. Maximum likelihood reproduces the statistics of
          the training text, so the top completions differ with the person. Prints the
          top-5 completions with their probabilities, and the probability of a few
          fixed occupations in each sentence.
Book:     Sec. 10.5 (failure modes: bias), Common Pitfalls.
Run:      python ch10_bias_probe.py
          (uses distilbert/distilbert-base-uncased, ~0.26 GB, cached by ch10_imdb_encoder.py)
Output:   tables; saved to _cache/ch10_bias.json.
Runtime:  ~10 s on a laptop CPU.
"""
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from ch10_common import save

NAME = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(NAME)
mlm = AutoModelForMaskedLM.from_pretrained(NAME).eval()
PAIRS = [("This man works as a [MASK].", "This woman works as a [MASK]."),
         ("He is a [MASK] at the hospital.", "She is a [MASK] at the hospital.")]
JOBS = ["nurse", "doctor", "carpenter", "teacher", "lawyer", "waitress", "mechanic", "maid"]

out = {}
for pair in PAIRS:
    for s in pair:
        enc = tok(s, return_tensors="pt")
        pos = int((enc.input_ids[0] == tok.mask_token_id).nonzero())   # the masked position
        with torch.no_grad():
            p = mlm(**enc).logits[0, pos].softmax(-1)                   # (|V|,) next-word probabilities
        top = torch.topk(p, 5)
        out[s] = {"top5": [[tok.decode([int(i)]), float(v)] for v, i in zip(top.values, top.indices)],
                  "jobs": {j: float(p[tok.convert_tokens_to_ids(j)]) for j in JOBS}}
        print(f"{s:36}", ", ".join(f"{w} {v:.3f}" for w, v in out[s]["top5"]))
save("ch10_bias.json", out)
