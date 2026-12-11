"""Retrieval experiments on the course handbook (Chapter 12, Sec. 12.2).

What:     1. BM25 vs dense (MiniLM, bge-small) vs hybrid (RRF) vs hybrid + cross-encoder
             rerank: recall@1/3/5 and MRR on the 61 answerable questions, per question type;
          2. chunking ablation: chunk size, overlap, and the heading prefix (BM25, MiniLM,
             hybrid);
          3. cosine vs raw dot product: MiniLM without normalisation, and how the vector
             length grows with the chunk length;
          4. the best similarity score for answerable vs unanswerable questions (can a
             threshold say "not in the handbook"?);
          5. one MMR example: top-3 by cosine vs by MMR for a question with near-duplicate
             passages.
Book:     Table ch12-retrieval, Fig. ch12-chunking, the cosine-vs-dot paragraph, the
          "not stated" threshold paragraph and the MMR Going Further box.
Run:      python ch12_retrieval.py
Output:   _cache/ch12_retrieval.json and a printed summary.
Runtime:  about 2 min on a laptop CPU (models already downloaded).
"""
import time

import numpy as np

from ch12_common import (BGE, MINILM, BM25, Embedder, Reranker, Retriever, chunk_sections,
                         cosine_matrix, hit, load_questions, load_sections, mmr, mrr, rank,
                         recall_at_k, rrf, save)

KS = (1, 3, 5)


def evaluate(ranked, chunks, qs):
    out = {f"recall@{k}": recall_at_k(ranked, chunks, qs, k)[0] for k in KS}
    out["mrr"] = mrr(ranked, chunks, qs)
    out["by_type"] = {}
    for t in sorted({q["type"] for q in qs}):
        idx = [i for i, q in enumerate(qs) if q["type"] == t]
        sub_r, sub_q = [ranked[i] for i in idx], [qs[i] for i in idx]
        out["by_type"][t] = {f"recall@{k}": recall_at_k(sub_r, chunks, sub_q, k)[0] for k in KS}
    return out


def methods_table(secs, qs):
    chunks = chunk_sections(secs, 60, 15)
    res, ranked_all = {}, {}
    mini, bge = Embedder(MINILM), Embedder(BGE)
    rer = Reranker()
    for name, emb in [("MiniLM", mini), ("bge", bge)]:
        r = Retriever(chunks, emb, rer)
        t0 = time.time()
        for m in (["bm25"] if name == "MiniLM" else []) + ["dense", "hybrid", "rerank"]:
            ranked = [r.search(q["question"], m, k=20) for q in qs]
            key = "bm25" if m == "bm25" else f"{m}-{name}"
            res[key] = evaluate(ranked, chunks, qs)
            ranked_all[key] = ranked
            print(f"{key:16s} R@1 {res[key]['recall@1']:.3f} R@3 {res[key]['recall@3']:.3f} "
                  f"R@5 {res[key]['recall@5']:.3f} MRR {res[key]['mrr']:.3f} "
                  f"({time.time() - t0:.0f}s)")
    # questions that only one of BM25 / dense finds in its top 3 (for the text)
    b3 = recall_at_k(ranked_all["bm25"], chunks, qs, 3)[1]
    d3 = recall_at_k(ranked_all["dense-bge"], chunks, qs, 3)[1]
    res["only_bm25"] = [q["id"] for q, x, y in zip(qs, b3, d3) if x and not y]
    res["only_dense"] = [q["id"] for q, x, y in zip(qs, b3, d3) if y and not x]
    res["n_chunks"] = len(chunks)
    return res, mini, bge


def chunking(secs, qs, mini):
    res = []
    for size, overlap, head in [(30, 0, True), (30, 10, True), (60, 0, True), (60, 15, True),
                                (60, 15, False), (120, 30, True), (240, 60, True),
                                (10000, 0, True)]:
        chunks = chunk_sections(secs, size, overlap, head)
        r = Retriever(chunks, mini)
        row = {"size": size if size < 10000 else "section", "overlap": overlap,
               "heading": head, "n_chunks": len(chunks),
               "mean_words": float(np.mean([len(c.text.split()) for c in chunks]))}
        for m in ("bm25", "dense", "hybrid"):
            ranked = [r.search(q["question"], m, k=5) for q in qs]
            row[m] = {f"recall@{k}": recall_at_k(ranked, chunks, qs, k)[0] for k in (1, 3)}
        # evidence cut in two by a chunk boundary: no single chunk contains it
        row["evidence_split"] = int(sum(not any(hit(c.text, q["evidence"]) for c in chunks)
                                        for q in qs))
        res.append(row)
        print(row["size"], overlap, head, len(chunks), "split", row["evidence_split"],
              {m: round(row[m]["recall@3"], 3) for m in ("bm25", "dense", "hybrid")})
    return res


def cosine_vs_dot(secs, qs):
    chunks = chunk_sections(secs, 60, 15)
    raw = Embedder(MINILM, normalize=False)
    P = raw.encode([c.text for c in chunks])
    Q = raw.encode([q["question"] for q in qs], query=True)
    by_dot = [rank(P @ q) for q in Q]
    by_cos = [rank(cosine_matrix(q[None], P)[0]) for q in Q]
    norms = np.linalg.norm(P, axis=1)
    lens = np.array([len(c.text.split()) for c in chunks])
    out = {"dot": {f"recall@{k}": recall_at_k(by_dot, chunks, qs, k)[0] for k in KS},
           "cos": {f"recall@{k}": recall_at_k(by_cos, chunks, qs, k)[0] for k in KS},
           "norm_min": float(norms.min()), "norm_max": float(norms.max()),
           "norm_len_corr": float(np.corrcoef(norms, lens)[0, 1]),
           "top1_changed": int(sum(a[0] != b[0] for a, b in zip(by_dot, by_cos)))}
    print("cos vs dot", out)
    return out


def threshold(secs, all_qs, emb):
    chunks = chunk_sections(secs, 60, 15)
    P = emb.encode([c.text for c in chunks])
    Q = emb.encode([q["question"] for q in all_qs], query=True)
    best = (Q @ P.T).max(1)
    ans = [float(b) for b, q in zip(best, all_qs) if q["type"] != "unanswerable"]
    una = [float(b) for b, q in zip(best, all_qs) if q["type"] == "unanswerable"]
    # the best single threshold: answer only if the best score >= t
    cands = sorted(set(ans + una))
    acc = [(np.mean([a >= t for a in ans] + [u < t for u in una]), t) for t in cands]
    a_best, t_best = max(acc)
    out = {"answerable": ans, "unanswerable": una, "best_acc": float(a_best),
           "best_t": float(t_best),
           "ans_below_t": int(sum(a < t_best for a in ans)),
           "una_above_t": int(sum(u >= t_best for u in una))}
    print(f"threshold: answerable min {min(ans):.3f} median {np.median(ans):.3f}; "
          f"unanswerable max {max(una):.3f} median {np.median(una):.3f}; "
          f"best t {t_best:.3f} acc {a_best:.3f}")
    return out


def mmr_example(secs, emb):
    chunks = chunk_sections(secs, 60, 15)
    P = emb.encode([c.text for c in chunks])
    q = "What happens if I submit late?"
    qv = emb.encode([q], query=True)[0]
    cand = rank(P @ qv)[:10]
    top = cand[:3]
    picked = mmr(qv, P[cand], cand, k=3, lam=0.5)
    sim = cosine_matrix(P[cand], P[cand])
    out = {"query": q,
           "cosine_top3": [(chunks[i].id, chunks[i].section, float(P[i] @ qv)) for i in top],
           "mmr_top3": [(chunks[i].id, chunks[i].section, float(P[i] @ qv)) for i in picked],
           "pair_sim_top3": float(np.mean([sim[a, b] for a in range(3) for b in range(a + 1, 3)])),
           "pair_sim_mmr": float(np.mean([sim[cand.index(a), cand.index(b)]
                                          for x, a in enumerate(picked) for b in picked[x + 1:]]))}
    print("MMR", out)
    return out


if __name__ == "__main__":
    secs = load_sections()
    all_qs = load_questions()
    qs = [q for q in all_qs if q["type"] != "unanswerable"]
    res = {"n_questions": len(qs)}
    res["methods"], mini, bge = methods_table(secs, qs)
    res["chunking"] = chunking(secs, qs, mini)
    res["cos_vs_dot"] = cosine_vs_dot(secs, qs)
    res["threshold_bge"] = threshold(secs, all_qs, bge)
    res["threshold_minilm"] = threshold(secs, all_qs, mini)
    res["mmr"] = mmr_example(secs, mini)
    save("ch12_retrieval.json", res)
