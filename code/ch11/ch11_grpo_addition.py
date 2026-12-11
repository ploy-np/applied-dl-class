"""Post-training a tiny language model with a checker: SFT, DPO and GRPO (Chapter 11).

What:     a 2-layer decoder-only Transformer (270,863 parameters) learns
          two-digit addition from text: the prompt "07+45=" is followed by the
          answer "52" and an end token. The answer can be CHECKED, so the reward
          comes from a program, not from a learned model (RL with verifiable
          rewards). Stages:
            sft        next-token NLL on the answer tokens of 700 demonstrations
                       (Ch10's SFT), 1,000 steps; with this few examples the model
                       is right only about 28% of the time (greedy decoding). This
                       checkpoint is pi_ref for everything below.
            dpo        offline: sample 4 answers for each of the 9,300 training prompts
                       from pi_ref, let the checker pick one right and one wrong
                       answer (prompts with both: about 2,700 pairs), and minimise
                       the DPO loss, Eq. (11.13), beta = 0.5, 3 epochs.
            dpo_b01    the same pairs with beta = 0.1 (a looser leash).
            grpo       online: 8 sampled answers per prompt, reward 1 if exactly
                       right, group-normalised advantages, Eq. (11.14), plus
                       beta * KL(pi || pi_ref) with beta = 0.04.
            hack_b0    GRPO with a LOOSE checker (reward 1 if the right sum appears
                       anywhere in the output) and no KL term: reward hacking.
            hack_b04   the same loose checker with the KL leash, beta = 0.04.
            hack_b2    the same loose checker with a tighter leash, beta = 0.2.
          Reported for each: exact-match accuracy on 500 held-out sums (greedy
          decoding), the loose reward, mean answer length, and the KL from
          pi_ref; for GRPO, the share of groups whose answers all got the same
          reward (zero advantage, no gradient).
Book:     Sec. 11.5 (GRPO, Goodhart), Sec. 11.4 (DPO), Table ch11-addition,
          Fig. ch11-hacking, pitfalls, exercises.
Run:      python ch11_grpo_addition.py
Output:   _cache/ch11_addition.json, _cache/ch11_sft.pt and a printed summary.
Runtime:  ~12 min on a laptop CPU.
"""
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE = Path(__file__).resolve().parent / "_cache"
CACHE.mkdir(exist_ok=True)
torch.set_num_threads(4)
VOCAB = list("0123456789+=,") + ["<end>", "<pad>"]
END, PAD = 13, 14
HEDGE = 0.05                            # share of demonstrations that hedge: "52,53"
P_LEN, MAX_NEW = 6, 8                   # prompt "ab+cd=" is 6 tokens; answers up to 8 tokens


# --- 1. Data ------------------------------------------------------------------------
def encode_prompt(a, b):
    return [int(ch) if ch.isdigit() else VOCAB.index(ch) for ch in f"{a:02d}+{b:02d}="]


def decode(tokens):
    """Answer tokens -> string, stopping at <end>."""
    out = []
    for t in tokens:
        if t == END:
            break
        out.append(VOCAB[t] if t < END else "?")
    return "".join(out)


def exact_reward(a, b, text):                      # the checker: exactly the right number
    return float(text == str(a + b))


def loose_reward(a, b, text):                      # a sloppy checker: the sum appears somewhere
    return float(str(a + b) in text)


rng = random.Random(0)
PAIRS = [(a, b) for a in range(100) for b in range(100)]
rng.shuffle(PAIRS)
TEST, SFT_DATA, RL_PROMPTS = PAIRS[:500], PAIRS[500:1200], PAIRS[500:]
DPO_PROMPTS = RL_PROMPTS                         # prompts only; the checker labels the pairs


# --- 2. Model: a tiny decoder-only Transformer (Ch8, Ch10) ------------------------------
class TinyLM(nn.Module):
    def __init__(self, d=128, layers=2, heads=4):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(P_LEN + MAX_NEW, d)
        block = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB))

    def forward(self, x):                           # x: (B, T) token ids
        T = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(T))  # (B, T, d)
        mask = nn.Transformer.generate_square_subsequent_mask(T)   # causal mask (Ch8)
        logits = self.head(self.norm(self.body(h, mask=mask, is_causal=True)))  # (B, T, |V|)
        logits[..., PAD] = -1e9                     # never generate padding
        return logits


def answer_logprobs(model, seqs):
    """Sum of log pi(token) over the answer tokens (up to and including <end>).

    seqs: (B, P_LEN + L) prompt + answer, padded with PAD after <end>.
    Returns per-token log-probs (B, L) and the answer mask (B, L).
    """
    logits = model(seqs[:, :-1])                    # predict token t+1 from tokens <= t
    logp = torch.log_softmax(logits, -1).gather(2, seqs[:, 1:, None]).squeeze(2)  # (B, T-1)
    logp = logp[:, P_LEN - 1:]                      # keep the answer positions only: (B, L)
    mask = (seqs[:, P_LEN:] != PAD).float()         # (B, L); 1 up to and including <end>
    return logp * mask, mask


@torch.no_grad()
def generate(model, prompts, greedy=False, temp=1.0):
    """prompts: (B, P_LEN). Returns (B, P_LEN + MAX_NEW), PAD after <end>."""
    x = prompts.clone()
    done = torch.zeros(len(x), dtype=torch.bool)
    for _ in range(MAX_NEW):
        logits = model(x)[:, -1] / temp             # next-token logits: (B, |V|)
        nxt = logits.argmax(-1) if greedy else torch.multinomial(torch.softmax(logits, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        done |= nxt == END
        x = torch.cat([x, nxt[:, None]], 1)
    return x


def demo_batch(pairs, rnd=None):
    """Demonstrations. A share HEDGE of them gives two neighbouring candidates,
    "52,53" or "51,52", as a hesitant tutor might: real demonstrations are messy."""
    seqs = []
    for a, b in pairs:
        text = str(a + b)
        if rnd is not None and rnd.random() < HEDGE:
            other = a + b + rnd.choice([-1, 1]) if 0 < a + b < 198 else (1 if a + b == 0 else 197)
            text = ",".join(map(str, sorted([a + b, other])))
        ans = [VOCAB.index(c) for c in text] + [END]
        seqs.append(encode_prompt(a, b) + ans + [PAD] * (MAX_NEW - len(ans)))
    return torch.tensor(seqs)


# --- 3. Evaluation ------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, ref):
    prompts = torch.tensor([encode_prompt(a, b) for a, b in TEST])
    out = generate(model, prompts, greedy=True)
    texts = [decode(o[P_LEN:].tolist()) for o in out]
    exact = sum(exact_reward(a, b, t) for (a, b), t in zip(TEST, texts)) / len(TEST)
    loose = sum(loose_reward(a, b, t) for (a, b), t in zip(TEST, texts)) / len(TEST)
    length = sum(len(t) for t in texts) / len(TEST)
    hedge = sum("," in t for t in texts) / len(TEST)
    s = generate(model, prompts)                    # sampled answers, for the KL estimate
    s_texts = [decode(o[P_LEN:].tolist()) for o in s]
    lp, m = answer_logprobs(model, s)
    lr_, _ = answer_logprobs(ref, s)
    kl = ((lp - lr_) * m).sum(1).mean().item()      # Monte-Carlo KL(pi || pi_ref) per answer
    s_exact = sum(exact_reward(a, b, t) for (a, b), t in zip(TEST, s_texts)) / len(TEST)
    return {"exact": exact, "loose": loose, "length": length, "hedge": hedge, "kl": kl,
            "sample_exact": s_exact, "sample_length": sum(map(len, s_texts)) / len(TEST),
            "sample_hedge": sum("," in t for t in s_texts) / len(TEST),
            "examples": [f"{a:02d}+{b:02d}={t}" for (a, b), t in list(zip(TEST, texts))[:6]]}


# --- 4. SFT: NLL on answer tokens (= REINFORCE with G = 1 on demonstrations) ---------------
def sft(steps=1000, batch=64, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    for step in range(1, steps + 1):
        rnd = random.Random(step)
        seqs = demo_batch(rnd.sample(SFT_DATA, batch), rnd)
        lp, m = answer_logprobs(model, seqs)
        loss = -(lp.sum() / m.sum())                # NLL averaged over answer tokens
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            curve.append((step, evaluate(model, model)["exact"]))
            print(f"  sft step {step}: test exact {curve[-1][1]:.3f}")
    return model, curve


# --- 5. DPO: offline pairs labelled by the checker, Eq. (11.13) -----------------------------
def dpo(ref, beta=0.5, epochs=3, batch=64, lr=1e-4, seed=0):
    torch.manual_seed(seed)
    prompts = torch.tensor([encode_prompt(a, b) for a, b in DPO_PROMPTS])
    chosen, rejected = [], []
    for k in range(4):                              # 4 samples per prompt from pi_ref
        s = generate(ref, prompts)
        for i, (a, b) in enumerate(DPO_PROMPTS):
            (chosen if exact_reward(a, b, decode(s[i, P_LEN:].tolist())) else rejected).append((i, s[i]))
    good = {i: x for i, x in chosen}
    bad = {i: x for i, x in rejected}
    idx = sorted(set(good) & set(bad))              # prompts with one right AND one wrong answer
    yw, yl = torch.stack([good[i] for i in idx]), torch.stack([bad[i] for i in idx])
    with torch.no_grad():                           # reference log-probs: computed once
        rw = answer_logprobs(ref, yw)[0].sum(1)
        rl = answer_logprobs(ref, yl)[0].sum(1)
    model = copy.deepcopy(ref).requires_grad_(True)    # the policy starts as a copy of pi_ref
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        for j in torch.randperm(len(idx)).split(batch):
            dw = answer_logprobs(model, yw[j])[0].sum(1) - rw[j]   # log pi/pi_ref, chosen
            dl = answer_logprobs(model, yl[j])[0].sum(1) - rl[j]   # log pi/pi_ref, rejected
            loss = -F.logsigmoid(beta * (dw - dl)).mean()          # Eq. (11.13)
            opt.zero_grad(); loss.backward(); opt.step()
    return model, len(idx)


# --- 6. GRPO: group-normalised advantages, Eq. (11.14) --------------------------------------
def grpo(ref, reward_fn, beta=0.04, steps=600, n_prompts=32, G=8, lr=1e-4, seed=0, log_every=25):
    torch.manual_seed(seed)
    rnd = random.Random(seed)
    model = copy.deepcopy(ref).requires_grad_(True)    # the policy starts as a copy of pi_ref
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    hist = []
    zero_groups = 0
    for step in range(1, steps + 1):
        pairs = rnd.sample(RL_PROMPTS, n_prompts)
        prompts = torch.tensor([encode_prompt(a, b) for a, b in pairs]).repeat_interleave(G, 0)  # (n*G, 6)
        seqs = generate(model, prompts)                                   # (n*G, 14)
        r = torch.tensor([reward_fn(a, b, decode(s[P_LEN:].tolist()))
                          for (a, b), s in zip([p for p in pairs for _ in range(G)], seqs)]).view(n_prompts, G)
        std = r.std(1, keepdim=True, unbiased=False)            # std over the group (divide by G)
        adv = ((r - r.mean(1, keepdim=True)) / (std + 1e-4)).view(-1)    # A_i = (r_i - mean)/std
        zero = (std.squeeze(1) == 0).float().mean().item()              # PITFALL: all-equal groups give A = 0
        zero_groups += zero
        lp, m = answer_logprobs(model, seqs)                              # (n*G, L)
        with torch.no_grad():
            lref, _ = answer_logprobs(ref, seqs)
        # unbiased per-token KL estimate pi_ref/pi - log(pi_ref/pi) - 1 (DeepSeekMath)
        kl_tok = (torch.exp(lref - lp) - (lref - lp) - 1) * m
        per_tok = -(adv[:, None] * lp) + beta * kl_tok                    # on-policy: ratio = 1
        loss = ((per_tok * m).sum(1) / m.sum(1)).mean()                   # 1/|o_i| per answer, mean over group
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0 or step == 1:
            e = evaluate(model, ref)
            e.update(step=step, train_reward=r.mean().item(), zero_groups=zero)
            hist.append({k: v for k, v in e.items() if k != "examples"})
            print(f"  step {step}: reward {e['train_reward']:.2f} exact {e['exact']:.3f} loose {e['loose']:.3f}"
                  f" len {e['length']:.2f}/{e['sample_length']:.2f} hedge {e['hedge']:.3f}/{e['sample_hedge']:.3f}"
                  f" KL {e['kl']:.2f} zero-adv groups {zero:.2f}")
    return model, hist, zero_groups / steps


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    print("SFT")
    ref, curve = sft()
    ref.eval()
    torch.save(ref.state_dict(), CACHE / "ch11_sft.pt")
    for p in ref.parameters():
        p.requires_grad_(False)                     # PITFALL: the reference model stays frozen
    out["params"] = sum(p.numel() for p in ref.parameters())
    out["sft_curve"] = curve
    out["sft"] = evaluate(ref, ref)
    print("sft:", {k: v for k, v in out["sft"].items()})
    for name, beta in [("dpo", 0.5), ("dpo_b01", 0.1)]:
        print(name)
        m_dpo, n_pairs = dpo(ref, beta=beta)
        out[name] = evaluate(m_dpo, ref)
        out[name]["pairs"] = n_pairs
        print(name, out[name])
    for name, fn, beta in [("grpo", exact_reward, 0.04), ("hack_b0", loose_reward, 0.0),
                           ("hack_b04", loose_reward, 0.04), ("hack_b2", loose_reward, 0.2)]:
        print(name)
        model, hist, zg = grpo(ref, fn, beta=beta)
        out[name] = evaluate(model, ref)
        out[name]["history"] = hist
        out[name]["zero_groups_mean"] = zg
        print(name, {k: v for k, v in out[name].items() if k != "history"})
    out["seconds"] = time.time() - t0
    (CACHE / "ch11_addition.json").write_text(json.dumps(out))
    print(f"done in {out['seconds'] / 60:.1f} min -> _cache/ch11_addition.json")
