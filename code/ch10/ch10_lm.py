"""A real language model on the chapter's running sentence, and how big LLMs are.

What:     runs GPT-2 small (124M parameters, Hugging Face "openai-community/gpt2")
          on the running sentence "The midterm is on Friday" and measures:
            1. the probability of every next word, -ln p, the NLL and the
               perplexity, Eq. (10.3)-(10.4), with GPT-2 small and Qwen2.5-1.5B,
               with and without a one-line context (the book's numbers are
               illustrative; these are real);
            2. Qwen2.5-1.5B's next-token distribution after "...: The midterm is on", with
               temperature (Eq. 7.16, Sec. 10.3) and the top-p set (Eq. 10.7);
            3. the parameter count of GPT-2 against N ~ |V| d + 12 L d^2 (Eq. 10.5),
               and the exact count of Llama 3 8B from its published shape;
            4. the KV cache: bytes per token (Eq. 10.6) for GPT-2 and Llama 3 8B,
               and the speed of generating 200 tokens with and without it;
            5. LoRA: trainable parameters with peft on Qwen2.5-1.5B (r = 8).
Book:     Sec. 10.1 (next-token classifier, NLL, PPL; Figs. 10.2-10.3), Sec. 10.2
          (parameter count, memory rule, KV cache), Sec. 10.3 (temperature, top-p;
          Fig. 10.6), Sec. 10.4 (LoRA).
Run:      python ch10_lm.py
          (downloads GPT-2 small, ~0.5 GB, and Qwen2.5-1.5B, ~3 GB, into the
          Hugging Face cache on first use)
Output:   printed tables; everything is also saved to _cache/ch10_lm.json, which
          ch10_check_numbers.py and figures-src/ch10_figures.py read.
Runtime:  ~2 min on a laptop CPU (the no-cache generation is most of it).
"""
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)
torch.manual_seed(0)
out = {}

# --- 1. NLL and perplexity of the running sentence, Eq. (10.3)-(10.4) -------------
PREFIX = "Reminder for students in the deep learning course: "   # a context for the sentence
SENTENCE = "The midterm is on Friday"
WORDS = ["midterm", "is", "on", "Friday"]          # the 4 predictions made after "The"


def word_nll(lm, tok, prefix, bos=""):
    """-ln p of each word after 'The', given prefix + 'The ...' (sum over its subword tokens)."""
    text = bos + prefix + SENTENCE
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    ids, offs = enc.input_ids, enc.offset_mapping[0]           # ids: (1, T)
    with torch.no_grad():
        logp = torch.log_softmax(lm(ids).logits[0, :-1].float(), -1)   # (T-1, |V|)
    t = ids[0, 1:]                                  # target = input shifted left by one
    nll = -logp[torch.arange(len(t)), t]            # (T-1,): -ln p(true next token)
    start = len(bos + prefix) + len("The")          # character where the predicted words begin
    res = {w: 0.0 for w in WORDS}
    pieces = []
    for k, (a, b) in enumerate(offs[1:].tolist()):
        if a < start:
            continue
        word = text[start:].split()[len(text[start:b].split()) - 1]
        res[word] += float(nll[k])                   # a word split into pieces: add their -ln p
        pieces.append([tok.decode([int(t[k])]), float(nll[k])])
    L = sum(res.values()) / len(WORDS)              # Eq. (10.3): mean over the 4 positions
    return {"word_nll": res, "word_p": {w: math.exp(-v) for w, v in res.items()},
            "L": L, "PPL": math.exp(L), "pieces": pieces}


tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
lm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
qtok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
qlm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float32).eval()
out["sentence"] = {}
for mname, (m, t_, bos) in {"gpt2": (lm, tok, tok.bos_token),   # <|endoftext|> starts a document
                            "qwen": (qlm, qtok, "")}.items():
    for pname, prefix in [("bare", ""), ("course", PREFIX)]:
        r = word_nll(m, t_, prefix, bos)
        out["sentence"][f"{mname}_{pname}"] = r
        print(f"{mname:5} {pname:7}", {w: round(v, 3) for w, v in r["word_nll"].items()},
              f"L = {r['L']:.3f}, PPL = {r['PPL']:.1f}")

# --- 2. The next-token distribution after "...: The midterm is on" (Qwen2.5-1.5B) --------
ctx = qtok(PREFIX + "The midterm is on", return_tensors="pt").input_ids
with torch.no_grad():
    z = qlm(ctx).logits[0, -1].float()              # (|V|,) logits for the next token
p = torch.softmax(z, -1)
top = torch.topk(p, 10)
print("\nnext token after '...: The midterm is on':")
for pr, i in zip(top.values, top.indices):
    print(f"  {qtok.decode([int(i)])!r:14} {float(pr):.3f}")
fri = qtok.encode(" Friday")[0]
rank = int((p > p[fri]).sum()) + 1
days = {d: float(p[qtok.encode(" " + d)[0]]) for d in
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}


def top_p_set(probs, top_p):
    """Smallest set of tokens whose probabilities sum to >= top_p (Eq. 10.7)."""
    s, _ = torch.sort(probs, descending=True)
    k = int((torch.cumsum(s, 0) < top_p).sum()) + 1
    return k, float(s[:k].sum())


temps = {}
for tau in [0.5, 0.7, 1.0, 1.5, 2.0]:
    pt = torch.softmax(z / tau, -1)                  # temperature, Eq. (7.16)
    H = float(-(pt * torch.log(pt.clamp_min(1e-30))).sum())
    k90, m90 = top_p_set(pt, 0.9)
    temps[str(tau)] = {"p_top1": float(pt.max()), "p_friday": float(pt[fri]),
                       "entropy": H, "top_p_0.9_size": k90,
                       "top10": [[qtok.decode([int(i)]), float(pt[i])] for i in torch.topk(pt, 10).indices]}
    print(f"tau={tau}: top-1 {float(pt.max()):.3f}, Friday {float(pt[fri]):.3f},"
          f" entropy {H:.2f} nats, top-p(0.9) keeps {k90} tokens")
out["next_token"] = {"top10": [[qtok.decode([int(i)]), float(pr)] for pr, i in zip(top.values, top.indices)],
                     "friday_p": float(p[fri]), "friday_rank": rank, "days": days,
                     "vocab": int(z.numel()), "temperature": temps}
del qlm

# --- 3. Parameter counts, Eq. (10.5) ------------------------------------------------
N_gpt2 = sum(q.numel() for q in lm.parameters())    # tied: wte is also the LM head
cfg = lm.config
V, d, L = cfg.vocab_size, cfg.n_embd, cfg.n_layer
block = sum(q.numel() for q in lm.transformer.h[0].parameters())
out["params"] = {
    "gpt2_actual": N_gpt2, "gpt2_V": V, "gpt2_d": d, "gpt2_L": L, "gpt2_ctx": cfg.n_positions,
    "gpt2_embed": V * d, "gpt2_pos": cfg.n_positions * d, "gpt2_block": block,
    "gpt2_formula": V * d + 12 * L * d * d,
    "gpt3_formula": 50257 * 12288 + 12 * 96 * 12288 ** 2,
}
# Llama 3 8B from its published shape (Grattafiori et al. 2024, Table 3):
# 32 layers, d = 4096, FFN 14,336 (SwiGLU: 3 matrices), 32 query heads and 8 KV heads
# of size 128 (grouped-query attention), vocabulary 128,256, untied output layer.
Lq, dq, ffn, nkv, dh, Vq = 32, 4096, 14336, 8, 128, 128256
attn = dq * dq + 2 * dq * nkv * dh + dq * dq           # W^Q, W^K, W^V (8 heads), W^O
mlp = 3 * dq * ffn                                       # gate, up, down projections
layer = attn + mlp + 2 * dq                              # + two RMSNorm gains
llama = 2 * Vq * dq + Lq * layer + dq                    # embedding + output layer + final norm
out["params"].update({"llama3_8b_exact": llama, "llama3_8b_formula": Vq * dq + 12 * Lq * dq * dq,
                      "llama3_8b_layer": layer, "llama3_8b_mlp_share": Lq * mlp / llama})
print(f"\nGPT-2 small: {N_gpt2:,} parameters; formula {V * d + 12 * L * d * d:,}")
print(f"Llama 3 8B: exact {llama:,}; formula {Vq * dq + 12 * Lq * dq * dq:,}")

# --- 4. KV cache, Eq. (10.6) ------------------------------------------------------------
def kv_bytes_per_token(n_layers, n_kv_heads, d_head, bytes_per_number=2):
    return 2 * n_layers * n_kv_heads * d_head * bytes_per_number   # 2 = K and V


out["kv"] = {"gpt2_fp32": kv_bytes_per_token(12, 12, 64, 4),
             "llama3_8b": kv_bytes_per_token(32, 8, 128),
             "llama3_8b_if_mha": kv_bytes_per_token(32, 32, 128)}
gen = {}
prompt = tok(SENTENCE, return_tensors="pt")
for use_cache in (True, False):
    t0 = time.perf_counter()
    with torch.no_grad():
        o = lm.generate(**prompt, max_new_tokens=200, min_new_tokens=200, do_sample=False,
                        use_cache=use_cache, pad_token_id=tok.eos_token_id)
    gen[str(use_cache)] = time.perf_counter() - t0
    if use_cache:
        greedy_text = tok.decode(o[0])
print(f"200 new tokens: {gen['True']:.1f} s with the KV cache, {gen['False']:.1f} s without")
out["kv"]["gen_seconds"] = gen
out["greedy_continuation"] = greedy_text[:300]

# --- 5. LoRA trainable parameters with peft (r = 8 on W^Q and W^V) --------------------------
from peft import LoraConfig, get_peft_model   # noqa: E402

qwen = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16)
n_all = sum(q.numel() for q in qwen.parameters())
out["qwen"] = {"params": n_all, "bytes_bf16": sum(q.numel() * q.element_size() for q in qwen.parameters()),
               "hidden": qwen.config.hidden_size, "layers": qwen.config.num_hidden_layers,
               "kv_heads": qwen.config.num_key_value_heads, "heads": qwen.config.num_attention_heads}
for name, targets_ in [("qv", ["q_proj", "v_proj"]),
                       ("all", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])]:
    m = get_peft_model(qwen, LoraConfig(r=8, lora_alpha=16, target_modules=targets_))
    tr = sum(q.numel() for q in m.parameters() if q.requires_grad)
    out["qwen"][f"lora_{name}"] = tr
    print(f"LoRA r=8 on {name}: {tr:,} trainable of {n_all:,} ({100 * tr / n_all:.3f}%)")
    qwen = m.unload()                                    # remove the adapters again

(CACHE / "ch10_lm.json").write_text(json.dumps(out, indent=1))
print("saved", CACHE / "ch10_lm.json")
