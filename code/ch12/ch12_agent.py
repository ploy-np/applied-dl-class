"""The course-assistant agent on a small task set (Chapter 12, Secs. 12.4 and 12.6).

What:     16 tasks with checkable answers, from one-tool look-ups ("When is the
          midterm?") to multi-step calculations that need the student's scores, a rule
          from the handbook and the calculator ("What final-exam score do I need for a
          B?"), including two traps (the 40-point pass rule; the missed-midterm
          re-weighting). The policy is Qwen3-4B-Instruct-2507 through its tool-calling chat
          template (ch12_common.run_agent). Runs:
            1. no tools: the same model answers with the top-3 passages in the prompt
               (a fixed RAG workflow) and must do the arithmetic itself;
            2. agent, greedy, Qwen3-4B-Instruct-2507 and Qwen3-1.7B, with argument validation;
               and the 4B agent with a search tool that has a `k` argument;
            3. agent, greedy, 4B, validation off (a malformed call crashes the episode);
            4. agent, 4B, temperature 0.7, n = 8 runs per task: pass@1, pass@k (the
               unbiased estimator) and pass^k (all k runs succeed), and success against
               the number of tool calls the task needs (compounding errors).
Book:     the agent trace (Fig./Listing), Table ch12-agent, Fig. ch12-passk, the
          compounding-error and validation paragraphs.
Run:      python ch12_agent.py
Output:   _cache/ch12_agent.json (every trajectory).
Runtime:  about 2.5 h on an M1 Mac (MPS).
"""
import json
import re
from math import comb

import numpy as np

from ch12_common import (BGE, LLM, LLM_MID, SYSTEM, Embedder, HFPolicy, Retriever, load,
                         chunk_sections, load_sections, make_tools, run_agent, save)

S1 = {"homework": 85, "project_1": 78, "midterm": 64, "final": None}
S2 = {"homework": 92, "project_1": 88, "midterm": None, "final": None,
      "note": "missed the midterm with a medical certificate"}


def num(x):
    """A regex for a number printed with 0-2 decimals, e.g. 61.14 or 61.1 -> matches 61.14."""
    s = f"{x:.2f}"
    whole, dec = s.split(".")
    alts = [s, f"{whole}.{dec[0]}" if dec[1] == "0" else None, whole if dec == "00" else None]
    # not inside a longer number: "68" must not match "68.85", "61.14" not "61.145"
    return r"(?<![\d.])(" + "|".join(re.escape(a) for a in alts if a) + r")(?!\d|\.\d)"


# (id, question, scores, must match [all], must not match [any], tool calls needed)
TASKS = [
    ("L1", "When is the midterm exam?", S1, [r"19 december|december 19"], [], 1),
    ("L2", "Which form do I need to ask for an extension?", S1, [r"LS-1"], [], 1),
    ("L3", "How many GPU hours do I get per month?", S1, [num(20)], [], 1),
    ("L4", "When are the instructor's office hours?", S1, [r"tuesday"], [], 1),
    ("L5", "How many days do I have to request a regrade?", S1, [r"seven|\b7\b"], [], 1),
    ("L6", "Is a final course score of 74.996 a B or a B+?", S1, [r"B\+"], [], 1),
    ("C1", "What final-exam score do I need for a B?", S1, [num(61.14)], [], 3),
    ("C2", "What final-exam score do I need for an A?", S1, [num(89.71)], [], 3),
    ("C3", "What final-exam score do I need for a B+?", S1, [num(75.43)], [], 3),
    ("C4", "What final-exam score do I need for a C?", S1, [num(40)], [num(32.57) + r"(?!.*\b40\b)"], 3),
    ("C5", "My Project I was marked 85 and I submitted it two days late. What score do I get?",
     S1, [num(68)], [], 2),
    ("C6", "My Project I was marked 90 and I submitted it four days late. What score do I get?",
     S1, [r"\bzero\b|(?<![\d.])0(?![\d.])"], [], 1),
    ("C7", "My eight homework scores are 70, 85, 90, 40, 88, 92, 75 and 80. What is my "
     "homework component?", S1, [num(82.86)], [], 2),
    ("C8", "What is my weighted course score so far from homework, Project I and the midterm, "
     "out of 100?", S1, [num(48.6)], [], 3),
    ("C9", "I missed the midterm with a medical certificate. What final-exam score do I need "
     "for an A?", S2, [num(73.33)], [], 3),
    ("C10", "I missed the midterm with a medical certificate. What final-exam score do I need "
     "to pass the course with at least a D?", S2, [num(40)], [], 3),
]


def success(task, answer):
    _, _, _, must, must_not, _ = task
    if not answer:
        return False
    return (all(re.search(p, answer, re.I | re.S) for p in must)
            and not any(re.search(p, answer, re.I | re.S) for p in must_not))


def traj_dict(t, ok):
    return {"question": t.question, "answer": t.answer, "stopped": t.stopped, "success": ok,
            "n_calls": t.n_calls, "n_invalid": t.n_invalid,
            "steps": [{"kind": s.kind, "tool": s.tool, "args": s.args,
                       "obs": (s.observation or "")[:300],
                       "text": s.text[:400]} for s in t.steps]}


def run_tasks(policy, retriever, validate_calls=True, max_steps=8, expose_k=False):
    out = []
    for task in TASKS:
        tools = make_tools(retriever, task[2], expose_k=expose_k)
        t = run_agent(policy, task[1], tools, max_steps=max_steps, validate_calls=validate_calls)
        out.append(traj_dict(t, success(task, t.answer)))
    return out


def summary(rows):
    return {"success": float(np.mean([r["success"] for r in rows])),
            "mean_calls": float(np.mean([r["n_calls"] for r in rows])),
            "invalid_calls": int(sum(r["n_invalid"] for r in rows)),
            "tool_errors": int(sum(s["obs"].startswith("Error") for r in rows for s in r["steps"])),
            "zero_calls": int(sum(r["n_calls"] == 0 and r["n_invalid"] == 0 for r in rows)),
            "episodes_with_invalid": int(sum(r["n_invalid"] > 0 for r in rows)),
            "crashed": int(sum(r["stopped"] == "crash" for r in rows)),
            "max_steps": int(sum(r["stopped"] == "max_steps" for r in rows)),
            "lookup": float(np.mean([r["success"] for r, t in zip(rows, TASKS) if t[0][0] == "L"])),
            "calc": float(np.mean([r["success"] for r, t in zip(rows, TASKS) if t[0][0] == "C"]))}


def pass_at_k(n, c, k):
    """Unbiased estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n, c, k):
    """All k of k runs succeed, estimated without bias as C(c, k) / C(n, k)."""
    return comb(c, k) / comb(n, k)


WORKFLOW_SYSTEM = ("You are a teaching assistant for this course. Answer the student's question "
                   "from the handbook passages and the student's scores below. Base every fact "
                   "on them and cite passages by their id in square brackets. Keep the final "
                   "answer short.")


def workflow(policy, retriever):
    """No tools: top-3 passages + scores in the prompt, one answer."""
    rows = []
    for task in TASKS:
        ids = retriever.search(task[1], "hybrid", k=3)
        ctx = "\n".join(f"[{retriever.chunks[i].id}] {retriever.chunks[i].text}" for i in ids)
        msgs = [{"role": "system", "content": WORKFLOW_SYSTEM},
                {"role": "user", "content": f"Handbook passages:\n{ctx}\n\nMy scores: "
                 f"{json.dumps(task[2])}\n\nQuestion: {task[1]}"}]
        a = policy(msgs, None)
        rows.append({"question": task[1], "answer": a, "success": success(task, a),
                     "n_calls": 0, "n_invalid": 0, "stopped": "answer", "steps": []})
    return rows


def rescore(rows):
    """Recompute success from the stored answers (after a fix to the checker)."""
    for task, r in zip(TASKS, rows):
        r["success"] = success(task, r["answer"])
    return rows


if __name__ == "__main__":
    chunks = chunk_sections(load_sections(), 60, 15)
    ret = Retriever(chunks, Embedder(BGE))
    res = {"tasks": [{"id": t[0], "question": t[1], "needs": t[5]} for t in TASKS]}
    old = load("ch12_agent.json") or {}          # greedy runs are deterministic: reuse them

    pol = HFPolicy(LLM, max_new_tokens=400)
    for key, fn in [("workflow", lambda: workflow(pol, ret)), ("greedy", lambda: run_tasks(pol, ret)),
                    ("greedy_k", lambda: run_tasks(pol, ret, expose_k=True)),   # a `k` knob
                    ("noval", lambda: run_tasks(pol, ret, validate_calls=False))]:
        res[key] = rescore(old[key]) if key in old else fn()
    for k in ("workflow", "greedy", "greedy_k", "noval"):
        res[k + "_summary"] = summary(res[k])
        print(k, res[k + "_summary"])

    n = 8
    samp = HFPolicy(LLM, temperature=0.7, seed=0, max_new_tokens=400)
    runs = [run_tasks(samp, ret) for _ in range(n)]
    c = [sum(runs[r][i]["success"] for r in range(n)) for i in range(len(TASKS))]
    res["sampled"] = {"n": n, "c": c, "llm_calls": samp.calls,
                      "pass@k": {k: float(np.mean([pass_at_k(n, ci, k) for ci in c])) for k in (1, 2, 4, 8)},
                      "pass^k": {k: float(np.mean([pass_hat_k(n, ci, k) for ci in c])) for k in (1, 2, 4, 8)},
                      "by_needs": {m: float(np.mean([ci / n for ci, t in zip(c, TASKS) if t[5] == m]))
                                   for m in sorted({t[5] for t in TASKS})},
                      "mean_calls": float(np.mean([r["n_calls"] for run in runs for r in run])),
                      "runs": runs}
    print("sampled", {k: v for k, v in res["sampled"].items() if k != "runs"})
    save("ch12_agent.json", res)   # save before the comparison run

    del pol, samp
    if "greedy_mid" in old:
        res["greedy_mid"] = rescore(old["greedy_mid"])
    else:
        mid = HFPolicy(LLM_MID, max_new_tokens=400)
        res["greedy_mid"] = run_tasks(mid, ret)
    res["greedy_mid_summary"] = summary(res["greedy_mid"])
    print("Qwen3-1.7B", res["greedy_mid_summary"])
    save("ch12_agent.json", res)
