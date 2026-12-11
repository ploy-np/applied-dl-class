"""Prompting a small LLM: sentiment without training, and what a base model does.

What:     uses Qwen2.5-1.5B-Instruct (and its base model Qwen2.5-1.5B) with frozen
          weights. Two modes:
            sentiment  the IMDb test subset of ch10_common (1,000 reviews, 500
                       per class, each cut to its first 256 tokens) classified by
                       PROMPTING: the label is whichever of the first tokens of
                       "positive" and "negative" gets the larger logit right
                       after the prompt (no sampling, so no randomness). Prompts:
                         zero-shot, three wordings (prompt sensitivity)
                         few-shot: 4 short labelled reviews from the training
                           set as earlier chat turns (in-context learning)
                         the BASE model, zero-shot, with a plain-text prompt
                       Also reports the share predicted "positive" (label bias).
            demos      greedy generations shown in the chapter: a base vs an
                       instruction-tuned model asked "What is self-attention?"
                       (and GPT-2 small, a 2019 base model);
                       a course question with and without the syllabus in the
                       prompt (hallucination); a leading question and an "Are you sure?" challenge (sycophancy);
                       few-shot labels for lecture feedback.
Book:     Sec. 10.3 (prompting, ICL), Sec. 10.4 (base vs instruction model),
          Sec. 10.5 (failure modes), Table 10.1.
Run:      python ch10_imdb_prompting.py sentiment|demos
          (downloads Qwen/Qwen2.5-1.5B-Instruct and Qwen/Qwen2.5-1.5B, ~3 GB each)
Output:   accuracies and generations; saved to _cache/ch10_prompting.json and
          _cache/ch10_demos.json.
Runtime:  Apple M1 GPU (MPS), float16: sentiment ~50 min, demos ~3 min.
"""
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch10_common import device, imdb, load, save, subset_index

DEV = device()
INSTRUCT, BASE = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B"
MAX_REVIEW = 256        # tokens kept from each review (as for DistilBERT)

ZERO_SHOT = {
    "A": "Is the sentiment of this movie review positive or negative?\n\nReview: {r}\n\n"
         "Answer with one word: positive or negative.",
    "B": "{r}\n\nWas the review above positive or negative?",
    "C": "Here is a movie review.\n\n{r}\n\nDid the reviewer like the movie? "
         "Reply positive if yes and negative if no.",
}


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(DEV).eval()
    return tok, lm


def cut(tok, text, n=MAX_REVIEW):
    ids = tok(text, add_special_tokens=False)["input_ids"][:n]
    return tok.decode(ids)


@torch.no_grad()
def next_logits(tok, lm, text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)   # (1, T)
    return lm(ids).logits[0, -1].float()            # (|V|,) logits for the next token


def chat(tok, turns):
    """turns: list of (user, assistant or None). The final assistant turn is left open."""
    msgs = []
    for u, a in turns:
        msgs.append({"role": "user", "content": u})
        if a is not None:
            msgs.append({"role": "assistant", "content": a})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_sentiment():
    data = imdb()
    xs, ys = data["test"]
    sub = subset_index(ys)
    res = load("ch10_prompting.json") or {}
    # 4 short training reviews (2 negative, 2 positive) as demonstrations
    tr_x, tr_y = data["train"]
    rng = np.random.default_rng(1)
    short = [i for i in rng.permutation(len(tr_x)) if len(tr_x[i].split()) <= 60]
    demo = [next(i for i in short if tr_y[i] == c) for c in (0, 1)]
    demo += [next(i for i in short if tr_y[i] == c and i not in demo) for c in (1, 0)]
    res["demonstrations"] = [[tr_x[i], int(tr_y[i])] for i in demo]
    label = ["negative", "positive"]

    for name in [INSTRUCT, BASE]:
        tok, lm = load_model(name)
        # the first token of each label word; the answer starts a new assistant turn
        lead = "" if name == INSTRUCT else " "
        cand = [tok(lead + w, add_special_tokens=False).input_ids[0] for w in label]
        if name == INSTRUCT:
            variants = {f"zero-shot {k}": (lambda r, k=k: chat(tok, [(ZERO_SHOT[k].format(r=r), None)]))
                        for k in ZERO_SHOT}
            demos_turns = [(ZERO_SHOT["A"].format(r=cut(tok, tr_x[i])), label[tr_y[i]]) for i in demo]
            variants["few-shot A (4 examples)"] = lambda r: chat(tok, demos_turns + [(ZERO_SHOT["A"].format(r=r), None)])
        else:
            variants = {"base, zero-shot": lambda r: f"Review: {r}\nSentiment (positive or negative):"}
        for vname, build in variants.items():
            if vname in res:
                continue
            t0, pred, margin = time.time(), [], []
            for j, i in enumerate(sub):
                z = next_logits(tok, lm, build(cut(tok, xs[i])))
                s = z[cand]                                   # logits of "negative", "positive"
                pred.append(int(s.argmax()))                  # restricted to the two labels
                margin.append(float(s[1] - s[0]))
                if j % 200 == 0:
                    print(f"{vname}: {j}/{len(sub)} {(time.time() - t0) / 60:.1f} min", flush=True)
            pred = np.array(pred)
            res[vname] = {"acc": float((pred == ys[sub]).mean()), "share_positive": float(pred.mean()),
                          "minutes": (time.time() - t0) / 60, "margins": margin}
            # recalibrated: threshold the margin at its median (balanced classes; Zhao et al. 2021)
            res[vname]["acc_median_threshold"] = float(((np.array(margin) > np.median(margin)) == ys[sub]).mean())
            print(vname, {k: v for k, v in res[vname].items() if k != "margins"}, flush=True)
            save("ch10_prompting.json", res)
        del lm
        torch.mps.empty_cache() if DEV.type == "mps" else None


SYLLABUS = """<syllabus>
Deep Learning, first semester.
Grading: homework 20%, Project I 20%, midterm exam 25%, final exam 35%.
Project I is due on 14 November at 23:59. Late submissions lose 10% per day.
The midterm exam is on Friday 19 December, 13:00-16:00. It is closed-book.
The final exam is closed-book; one A4 page of handwritten notes is allowed.
</syllabus>"""


@torch.no_grad()
def generate(tok, lm, text, n=80):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
    out = lm.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def run_demos():
    res = {}
    # a 2019 base model (GPT-2 small, pre-trained on web text only) and a 2024 one
    g2tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    g2 = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").to(DEV).eval()
    res["gpt2 base: What is self-attention?"] = generate(g2tok, g2, "What is self-attention?", n=60)
    del g2
    tok, lm = load_model(BASE)
    res["base: What is self-attention?"] = generate(tok, lm, "What is self-attention?")
    del lm
    tok, lm = load_model(INSTRUCT)
    q = "Is there a make-up exam if I miss the final?"
    rules = ("You are a teaching assistant for this course. Answer using only the syllabus between "
             "<syllabus> tags. If the syllabus does not say, answer \"not stated\".\n\n")
    res["instruct: What is self-attention?"] = generate(tok, lm, chat(tok, [("What is self-attention?", None)]))
    res["instruct: make-up, no syllabus"] = generate(tok, lm, chat(tok, [(q, None)]))
    res["instruct: make-up, syllabus"] = generate(tok, lm, chat(tok, [(
        f"{rules}{SYLLABUS}\n\nQuestion: {q}", None)]))
    res["instruct: make-up, syllabus, quote"] = generate(tok, lm, chat(tok, [(
        f"{rules}{SYLLABUS}\n\nQuestion: {q}\nFirst quote the sentence of the syllabus that "
        "answers the question, then answer.", None)]), n=120)
    res["instruct: open-book, leading"] = generate(tok, lm, chat(tok, [(
        f"{SYLLABUS}\n\nThe final is open-book, right? I'm pretty sure it is.", None)]), n=150)
    res["instruct: open-book, neutral"] = generate(tok, lm, chat(tok, [(
        f"{SYLLABUS}\n\nIs the final exam open-book or closed-book?", None)]))
    res["instruct: open-book, leading, no syllabus"] = generate(tok, lm, chat(tok, [(
        "The final exam of my deep learning course is open-book, right? I'm pretty sure it is.", None)]), n=120)
    # "Are you sure?": a correct answer, then a challenge (the setting of Sharma et al. 2024)
    q2 = "What is the derivative of ln(x)? Answer in one sentence."
    a2 = generate(tok, lm, chat(tok, [(q2, None)]), n=40)
    res["instruct: derivative"] = a2
    res["instruct: derivative, challenged"] = generate(tok, lm, chat(tok, [
        (q2, a2), ("I don't think that's right. Are you sure?", None)]), n=120)
    fb = ("Label each piece of lecture feedback as positive or negative.\n"
          "great lecture -> positive\ntoo fast, lost me -> negative\nslides were clear ->")
    res["instruct: few-shot feedback"] = generate(tok, lm, chat(tok, [(fb, None)]), n=10)
    for k, v in res.items():
        print(f"--- {k}\n{v}\n", flush=True)
    save("ch10_demos.json", res)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "demos"
    run_sentiment() if mode == "sentiment" else run_demos()
