"""Generate an answer with a chat model: chat template, temperature and top-p.

What:     the minimal Hugging Face recipe of Listing 10.1. It wraps a system and a
          user message in the model's own chat template, then samples an answer
          with temperature tau = 0.7 (Eq. 7.16) and top-p = 0.9 (Eq. 10.7), three
          times with different seeds, and once greedily (do_sample=False).
Book:     Sec. 10.3 (decoding and prompting), Listing 10.1.
Run:      python ch10_generate.py
          (downloads Qwen/Qwen2.5-1.5B-Instruct, ~3 GB, on first use)
Output:   three sampled answers and one greedy answer.
Runtime:  ~1 min on a laptop CPU.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()

msgs = [{"role": "system", "content": "You are a teaching assistant for this course."},
        {"role": "user", "content": "Explain self-attention in two sentences."}]
# PITFALL: use the model's OWN chat template; a different one gives a prompt the model
# never saw in fine-tuning, and the answers degrade.
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt", return_dict=True)["input_ids"]   # (1, T)

for seed in range(3):
    torch.manual_seed(seed)                       # sampling is random: fix the seed to repeat it
    out = lm.generate(ids, max_new_tokens=80, do_sample=True,
                      temperature=0.7, top_p=0.9)  # Eq. (7.16) then Eq. (10.7)
    print(f"--- sample, seed {seed}\n", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))

out = lm.generate(ids, max_new_tokens=80, do_sample=False)   # greedy: arg max at every step
print("--- greedy\n", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
