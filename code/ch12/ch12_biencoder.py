"""Fine-tune a bi-encoder retriever with in-batch negatives (Chapter 12, Sec. 12.2).

What:     the last member of the book's metric-learning family (Ch5 triplet -> Ch7 SGNS
          -> Ch9 TransE -> Ch10 InfoNCE/CLIP). We have no labelled (question, passage)
          pairs, so a local instruct LLM (Qwen2.5-1.5B-Instruct) writes 3 questions for every handbook chunk
          (synthetic queries). MiniLM is then trained with the InfoNCE loss
              L = -(1/B) sum_i log softmax_j( cos(q_i, p_j) / tau )_i ,
          where the other B-1 passages in the batch are the negatives. Evaluation uses
          the 61 human-written answerable questions, which the model never sees.
          Runs: before training; trained with batch 32; trained with batch 4 (fewer
          negatives); 3 seeds each.
Book:     the "training the retriever" subsection and its numbers (Sec. 12.2).
Run:      python ch12_biencoder.py
Output:   _cache/ch12_synthetic_queries.json, _cache/ch12_biencoder.json.
Runtime:  about 4 min to write the queries (MPS) + about 1 min per training run (CPU).
"""
import random
import re

import numpy as np
import torch
import torch.nn.functional as F

from ch12_common import (LLM_OLD, MINILM, chunk_sections, device, load, load_questions,
                         load_sections, rank, recall_at_k, mrr, save)

TAU = 0.05


def write_queries(chunks, n=3):
    cached = load("ch12_synthetic_queries.json")
    if cached:
        return cached
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = device()
    tok = AutoTokenizer.from_pretrained(LLM_OLD)
    lm = AutoModelForCausalLM.from_pretrained(LLM_OLD, dtype=torch.float16).to(dev).eval()
    out = []
    for c in chunks:
        msgs = [{"role": "user", "content":
                 f"Here is a passage from a university course handbook.\n\n{c.text}\n\n"
                 f"Write {n} different questions a student might ask that this passage "
                 "answers. Use your own words, not the passage's wording. One question "
                 "per line, no numbering."}]
        ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                  return_tensors="pt").to(dev)
        with torch.no_grad():
            g = lm.generate(**ids, max_new_tokens=120, do_sample=False, temperature=None,
                            top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        text = tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        qs = [re.sub(r"^\s*(\d+[.)]|-|\*)\s*", "", l).strip() for l in text.splitlines()]
        qs = [q for q in qs if q.endswith("?")][:n]
        out += [{"chunk": c.id, "question": q} for q in qs]
    save("ch12_synthetic_queries.json", out)
    return out


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MINILM)
        self.model = AutoModel.from_pretrained(MINILM)

    def forward(self, texts):
        enc = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        H = self.model(**enc).last_hidden_state                 # (B, T, d)
        m = enc["attention_mask"].unsqueeze(-1).float()
        return F.normalize((H * m).sum(1) / m.sum(1), dim=-1)  # (B, d), unit length

    @torch.no_grad()
    def encode(self, texts, batch=64):
        self.eval()
        return torch.cat([self(texts[i:i + batch]) for i in range(0, len(texts), batch)]).numpy()


def info_nce(q, p, tau=TAU):
    """In-batch negatives: row i of S = q_i against every passage in the batch."""
    S = q @ p.T / tau                                           # (B, B)
    return F.cross_entropy(S, torch.arange(len(q)))             # the diagonal is correct


def evaluate(enc, chunks, qs):
    P = enc.encode([c.text for c in chunks])
    Q = enc.encode([q["question"] for q in qs])
    ranked = [rank(P @ q) for q in Q]
    return {"recall@1": recall_at_k(ranked, chunks, qs, 1)[0],
            "recall@3": recall_at_k(ranked, chunks, qs, 3)[0], "mrr": mrr(ranked, chunks, qs)}


def train(pairs, text_of, batch, seed, epochs=3, lr=2e-5):
    torch.manual_seed(seed)
    rnd = random.Random(seed)
    enc = Encoder()
    opt = torch.optim.AdamW(enc.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        rnd.shuffle(pairs)
        for i in range(0, len(pairs) - batch + 1, batch):
            b = pairs[i:i + batch]
            # two questions about the same chunk in one batch would be "negatives" of each
            # other's passage: a false negative. Keep one question per chunk per batch.
            seen, b2 = set(), []
            for x in b:
                if x["chunk"] not in seen:
                    seen.add(x["chunk"])
                    b2.append(x)
            enc.train()
            loss = info_nce(enc([x["question"] for x in b2]), enc([text_of[x["chunk"]] for x in b2]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return enc, losses


if __name__ == "__main__":
    chunks = chunk_sections(load_sections(), 60, 15)
    text_of = {c.id: c.text for c in chunks}
    qs = [q for q in load_questions() if q["type"] != "unanswerable"]
    pairs = write_queries(chunks)
    print(len(pairs), "synthetic questions, e.g.", pairs[:3])
    # leakage check: synthetic questions identical to a test question
    test = {q["question"].lower() for q in qs}
    res = {"n_pairs": len(pairs), "tau": TAU, "examples": pairs[:6],
           "overlap_with_test": sum(p["question"].lower() in test for p in pairs)}
    res["before"] = evaluate(Encoder(), chunks, qs)
    print("before", res["before"])
    for batch in (32, 4):
        runs = []
        for seed in range(3):
            enc, losses = train(list(pairs), text_of, batch, seed)
            r = evaluate(enc, chunks, qs)
            r["loss_first"], r["loss_last"] = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
            runs.append(r)
            print(f"batch {batch} seed {seed}", r)
        res[f"batch{batch}"] = {"runs": runs, **{k: float(np.mean([r[k] for r in runs]))
                                                 for k in ("recall@1", "recall@3", "mrr")}}
    res["ln_batch32"] = float(np.log(32))
    save("ch12_biencoder.json", res)
