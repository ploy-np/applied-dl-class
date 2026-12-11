"""Generation with retrieved passages (Chapter 12, Sec. 12.3).

What:     a local LLM (Qwen3-1.7B, thinking off, greedy) answers the 69 handbook
          questions under five conditions:
            closed   no passages: the model only knows what it was trained on;
            rag3     the top 3 passages of the best retriever (hybrid + rerank, bge),
                     with ids, and the instruction to cite them and to say "not stated";
            gold     only the passage that contains the evidence (an upper bound for
                     the generator: retrieval is perfect);
            pos1/5/9 9 passages: the gold one at position 1, 5 or 9, the others the
                     highest-ranked wrong passages ("lost in the middle");
            rag3-0.5B  rag3 with Qwen2.5-0.5B-Instruct (a smaller, older model).
          Scoring: an answer is correct if it matches the hand-written answer key
          (handbook/answers.json); it abstains if it says "not stated" (or
          similar); a citation is supported if the cited passage contains the evidence.
Book:     Table ch12-rag and the faithfulness/citation and lost-in-the-middle paragraphs.
Run:      python ch12_rag_generate.py
Output:   _cache/ch12_rag_generate.json (all answers, so they can be read and audited).
Runtime:  about 20 min on an M-series Mac (MPS); much longer on CPU.
"""
import json
import re

import numpy as np
import torch

from ch12_common import (BGE, DATA, LLM, LLM_SMALL, Embedder, Reranker, Retriever,
                         chunk_sections, device, hit, load_questions, load_sections, save)

KEY = json.loads((DATA / "answers.json").read_text())
ABSTAIN = re.compile(r"not stated|not mentioned|does not (say|mention|specify|contain|provide)|"
                     r"doesn't (say|mention|specify)|no information|not (provided|available|"
                     r"specified|included) in|cannot find|can't find|don't know|do not know", re.I)
CITE = re.compile(r"\[([a-z]+#\d+)\]")

SYS_RAG = ("You are a teaching assistant for a university course. Answer the student's "
           "question using only the handbook passages below. Cite the passage you used by "
           "its id in square brackets, e.g. [policies#1]. If the passages do not contain the "
           "answer, say exactly: not stated in the handbook. Answer in one or two sentences.")
SYS_CLOSED = ("You are a teaching assistant for a university course. Answer the student's "
              "question about the course. If you do not know, say exactly: not stated in the "
              "handbook. Answer in one or two sentences.")


def correct(qid, answer):
    if qid not in KEY:
        return None
    return all(any(re.search(p, answer, re.I) for p in group) for group in KEY[qid])


class LM:
    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").to(self.dev)
        g = self.lm.generate(**ids, max_new_tokens=100, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=self.tok.eos_token_id)
        return (self.tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip(),
                int(ids["input_ids"].shape[1]))


def prompt(question, passages):
    ctx = "\n\n".join(f"[{c.id}] {c.text}" for c in passages)
    return f"Handbook passages:\n\n{ctx}\n\nQuestion: {question}"


def score(rows, chunks_by_id):
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    out = {"correct": float(np.mean([r["correct"] for r in ans])),
           "false_abstain": float(np.mean([r["abstain"] for r in ans])),
           "abstain_unanswerable": float(np.mean([r["abstain"] for r in una])) if una else None,
           "prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows]))}
    cited = [r for r in ans if r["cites"]]
    if cited:
        out["cites_any"] = len(cited) / len(ans)
        out["citation_supported"] = float(np.mean(
            [any(c in chunks_by_id and hit(chunks_by_id[c].text, r["evidence"]) for c in r["cites"])
             for r in cited]))
        out["citation_invented"] = float(np.mean(
            [any(c not in r["shown"] for c in r["cites"]) for r in cited]))
    out["by_type"] = {t: float(np.mean([r["correct"] for r in ans if r["type"] == t]))
                      for t in sorted({r["type"] for r in ans})}
    return out


def run(lm, qs, passages_for, system):
    rows = []
    for q in qs:
        shown = passages_for(q)
        a, n_tok = lm(system, prompt(q["question"], shown) if shown is not None
                      else f"Question: {q['question']}")
        rows.append({"id": q["id"], "type": q["type"], "evidence": q["evidence"],
                     "answer": a, "prompt_tokens": n_tok,
                     "shown": [c.id for c in shown] if shown else [],
                     "correct": correct(q["id"], a) if q["type"] != "unanswerable" else None,
                     "abstain": bool(ABSTAIN.search(a)), "cites": CITE.findall(a)})
    return rows


if __name__ == "__main__":
    chunks = chunk_sections(load_sections(), 60, 15)
    by_id = {c.id: c for c in chunks}
    qs = load_questions()
    ret = Retriever(chunks, Embedder(BGE), Reranker())
    top = {q["id"]: ret.search(q["question"], "rerank", k=20) for q in qs}

    def gold_idx(q):
        return next(i for i, c in enumerate(chunks) if hit(c.text, q["evidence"]))

    def with_gold_at(pos):
        def f(q):
            if q["type"] == "unanswerable":
                return [chunks[i] for i in top[q["id"]][:9]]
            g = gold_idx(q)
            others = [chunks[i] for i in top[q["id"]] if not hit(chunks[i].text, q["evidence"])][:8]
            return others[:pos - 1] + [chunks[g]] + others[pos - 1:]
        return f

    conds = {
        "closed": (None, lambda q: None, SYS_CLOSED),
        "rag3": (None, lambda q: [chunks[i] for i in top[q["id"]][:3]], SYS_RAG),
        "gold": (None, lambda q: ([chunks[gold_idx(q)]] if q["type"] != "unanswerable"
                                  else [chunks[i] for i in top[q["id"]][:1]]), SYS_RAG),
        "pos1": (None, with_gold_at(1), SYS_RAG),
        "pos5": (None, with_gold_at(5), SYS_RAG),
        "pos9": (None, with_gold_at(9), SYS_RAG),
    }
    res = {}
    lm = LM(LLM)
    for name, (_, f, system) in conds.items():
        rows = run(lm, qs, f, system)
        res[name] = {"summary": score(rows, by_id), "rows": rows}
        print(name, json.dumps(res[name]["summary"]))
    del lm
    lm = LM(LLM_SMALL)
    rows = run(lm, qs, conds["rag3"][1], SYS_RAG)
    res["rag3-0.5B"] = {"summary": score(rows, by_id), "rows": rows}
    print("rag3-0.5B", json.dumps(res["rag3-0.5B"]["summary"]))
    # retrieval recall@3 of the passages shown in rag3, for the "retrieval vs generation" split
    ans = [q for q in qs if q["type"] != "unanswerable"]
    rec = [any(hit(chunks[i].text, q["evidence"]) for i in top[q["id"]][:3]) for q in ans]
    rag = {r["id"]: r for r in res["rag3"]["rows"]}
    res["rag3_split"] = {
        "recall@3": float(np.mean(rec)),
        "correct_given_retrieved": float(np.mean([rag[q["id"]]["correct"] for q, h in zip(ans, rec) if h])),
        "correct_given_missed": float(np.mean([rag[q["id"]]["correct"] for q, h in zip(ans, rec) if not h]))
        if not all(rec) else None,
        "n_missed": int(sum(not h for h in rec))}
    print(res["rag3_split"])
    save("ch12_rag_generate.json", res)
