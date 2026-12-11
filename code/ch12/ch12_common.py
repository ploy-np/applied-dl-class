"""Reusable parts of the Chapter 12 RAG pipeline and agent loop.

What:     everything the Chapter 12 experiments (and the Appendix C/D labs) share,
          written without any RAG or agent framework so that every step is visible:
            1. the course-handbook corpus and its labelled questions
               (./handbook/), and a word-window chunker;
            2. retrieval: BM25 (written out), dense retrieval with a small sentence
               encoder (cosine = dot product of L2-normalised vectors), reciprocal
               rank fusion (hybrid), cross-encoder reranking, MMR;
            3. retrieval metrics: recall@k and MRR, judged by an evidence string;
            4. tools described by JSON schemas, a small schema validator, a safe
               calculator, and a minimal agent loop (parse -> validate -> execute ->
               observe, with a max-steps guard) driven by a local instruct LLM or by
               a scripted policy.
Book:     Sec. 12.1-12.4: cosine vs dot product (Eq. (12.1)-(12.2)), BM25 (12.3),
          RRF (12.4), recall@k (12.5), MMR (Going Further), tool schemas and
          validation, the agent loop (Listing 12.2).
Run:      imported by ch12_retrieval.py, ch12_rag_generate.py, ch12_agent.py,
          ch12_injection.py; `python ch12_common.py` runs a smoke test.
Needs:    torch, transformers (models are downloaded on first use: about 90 MB for
          all-MiniLM-L6-v2 and the MiniLM cross-encoder, 130 MB for bge-small,
          8 GB for Qwen3-4B-Instruct-2507, 3.4 GB for Qwen3-1.7B,
          1 GB / 3 GB for Qwen2.5-0.5B/1.5B-Instruct). No API key, no paid service.
Runtime:  the smoke test takes < 30 s on a laptop CPU.
"""
import ast
import json
import math
import operator
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "handbook"                    # the course handbook: 8 Markdown files + questions
CACHE = HERE / "_cache"
CACHE.mkdir(exist_ok=True)

# Model names (Hugging Face Hub); all small enough for a laptop.
MINILM = "sentence-transformers/all-MiniLM-L6-v2"   # 22.7M params, 384-d, mean pooling
BGE = "BAAI/bge-small-en-v1.5"                       # 33.4M params, 384-d, CLS pooling
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"     # cross-encoder, one relevance logit
LLM = "Qwen/Qwen3-4B-Instruct-2507"                  # the chapter's LLM (no thinking mode)
LLM_MID = "Qwen/Qwen3-1.7B"                          # smaller comparison; thinking mode off
LLM_OLD = "Qwen/Qwen2.5-1.5B-Instruct"               # writes the synthetic queries (biencoder)
LLM_SMALL = "Qwen/Qwen2.5-0.5B-Instruct"


def device():
    """Apple-silicon GPU if present, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save(name, obj):
    (CACHE / name).write_text(json.dumps(obj, indent=1))


def load(name):
    p = CACHE / name
    return json.loads(p.read_text()) if p.exists() else None


# =============================================================================
# 1. Corpus, questions and chunking
# =============================================================================
@dataclass
class Chunk:
    id: str        # e.g. "policies#3"
    doc: str       # source document title, kept as metadata for citations
    section: str   # section heading
    text: str      # what gets embedded / indexed


def load_sections(folder=DATA):
    """Every '## Section' of every handbook file -> (file stem, doc title, heading, text)."""
    out = []
    for f in sorted(folder.glob("*.md")):
        doc, head, buf = None, None, []
        for line in f.read_text().splitlines():
            if line.startswith("# "):
                doc = line[2:].strip()
            elif line.startswith("## "):
                if head and buf:
                    out.append((f.stem, doc, head, " ".join(buf)))
                head, buf = line[3:].strip(), []
            elif line.strip():
                buf.append(line.strip())
        if head and buf:
            out.append((f.stem, doc, head, " ".join(buf)))
    return out


def load_questions():
    return json.loads((DATA / "questions.json").read_text())


def chunk_sections(sections, size=60, overlap=15, with_heading=True):
    """Split each section into windows of `size` words that overlap by `overlap`.

    Windows never cross a section boundary (a section is one topic). With
    with_heading=True the document title and section heading are prepended to
    every chunk: the metadata travels with the text, so a chunk that says
    "lose 10% per day" still says *what* is late.
    """
    assert 0 <= overlap < size
    chunks, count = [], Counter()
    for stem, doc, head, text in sections:
        words = text.split()
        step = size - overlap
        starts = list(range(0, max(len(words) - overlap, 1), step))
        for j, s in enumerate(starts):
            body = " ".join(words[s:s + size])
            full = f"{doc} > {head}: {body}" if with_heading else body
            count[stem] += 1
            chunks.append(Chunk(f"{stem}#{count[stem]}", doc, head, full))
    return chunks


def normalise(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def hit(chunk_text, evidence):
    """A retrieved chunk counts as relevant if it contains the evidence string."""
    return normalise(evidence) in normalise(chunk_text)


# =============================================================================
# 2. Retrieval
# =============================================================================
STOP = set("""a an the of to in on for and or is are be do does did i my me can
could what when where which who how why will would should it its this that with at
by from as if into am was were have has any much many there their our your you""".split())


def tokenize(text):
    """Lower-case word tokens; keeps codes such as 'ls-1', 'lab-b214', '3.12' whole."""
    toks = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    return [t for t in toks if t not in STOP]


class BM25:
    """Okapi BM25, Eq. (12.3):
        score(q, d) = sum_{t in q} IDF(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b |d|/avgdl))
    with IDF(t) = ln(1 + (N - n_t + 0.5)/(n_t + 0.5)) (the non-negative variant)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], float)
        self.avgdl = self.len.mean()
        N = len(self.docs)
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query):
        s = np.zeros(len(self.docs))
        for t in tokenize(query):
            if t not in self.idf:
                continue                       # a word no chunk contains adds nothing
            f = np.array([d[t] for d in self.docs], float)
            norm = self.k1 * (1 - self.b + self.b * self.len / self.avgdl)
            s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


class Embedder:
    """A sentence encoder: Transformer -> pooling -> (optionally) L2 normalisation.

    MiniLM (all-MiniLM-L6-v2) mean-pools the token vectors; bge-small uses the
    [CLS] vector and a fixed instruction in front of queries, as its model card
    recommends. normalize=False keeps the raw pooled vectors so that we can see
    what the dot product does with lengths (Sec. 12.1).
    """

    def __init__(self, name=MINILM, normalize=True, dev=None):
        from transformers import AutoModel, AutoTokenizer
        self.name, self.normalize = name, normalize
        self.dev = dev or torch.device("cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.dev).eval()
        self.cls = "bge" in name.lower()
        self.query_prefix = ("Represent this sentence for searching relevant passages: "
                             if self.cls else "")

    @torch.no_grad()
    def encode(self, texts, query=False, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            part = [self.query_prefix + t if query else t for t in texts[i:i + batch]]
            enc = self.tok(part, padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(self.dev)
            H = self.model(**enc).last_hidden_state            # H: (B, T, d)
            if self.cls:
                v = H[:, 0]                                    # [CLS]: (B, d)
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
                v = (H * m).sum(1) / m.sum(1)                  # mean over real tokens: (B, d)
            if self.normalize:
                v = torch.nn.functional.normalize(v, dim=-1)   # ||v|| = 1, Eq. (12.2)
            out.append(v.cpu())
        return torch.cat(out).numpy()                          # (n, d)


def cosine_matrix(Q, P):
    """cos(q, p) = q.p / (|q||p|), Eq. (12.1). Q: (m, d), P: (n, d) -> (m, n)."""
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    return Qn @ Pn.T


def rank(scores):
    """Indices sorted by decreasing score (ties broken by index, deterministically)."""
    return list(np.lexsort((np.arange(len(scores)), -np.asarray(scores))))


def rrf(rankings, k=60):
    """Reciprocal rank fusion, Eq. (12.4): score(d) = sum_r 1/(k + rank_r(d)), ranks from 1."""
    s = Counter()
    for r in rankings:
        for pos, d in enumerate(r, start=1):
            s[d] += 1.0 / (k + pos)
    n = max(max(r) for r in rankings) + 1
    return rank(np.array([s[i] for i in range(n)]))


class Reranker:
    """Cross-encoder: reads (query, chunk) together and outputs one relevance logit."""

    def __init__(self, name=RERANKER, dev=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev = dev or torch.device("cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.dev).eval()

    @torch.no_grad()
    def scores(self, query, texts):
        enc = self.tok([query] * len(texts), texts, padding=True, truncation=True,
                       max_length=320, return_tensors="pt").to(self.dev)
        return self.model(**enc).logits[:, 0].cpu().numpy()   # (len(texts),)


def mmr(q_vec, cand_vecs, cand_ids, k=3, lam=0.5):
    """Maximal marginal relevance (Carbonell & Goldstein 1998), greedy:
        next = argmax_{d not chosen} [ lam*cos(q,d) - (1-lam)*max_{s chosen} cos(d,s) ]."""
    rel = cosine_matrix(q_vec[None], cand_vecs)[0]
    sim = cosine_matrix(cand_vecs, cand_vecs)
    chosen = []
    while len(chosen) < min(k, len(cand_ids)):
        best, best_s = None, -np.inf
        for i in range(len(cand_ids)):
            if i in chosen:
                continue
            red = max((sim[i, j] for j in chosen), default=0.0)
            s = lam * rel[i] - (1 - lam) * red
            if s > best_s:
                best, best_s = i, s
        chosen.append(best)
    return [cand_ids[i] for i in chosen]


class Retriever:
    """BM25, dense, hybrid (RRF) and reranked retrieval over one list of chunks."""

    def __init__(self, chunks, embedder=None, reranker=None):
        self.chunks = chunks
        self.texts = [c.text for c in chunks]
        self.bm25 = BM25(self.texts)
        self.emb = embedder
        self.P = embedder.encode(self.texts) if embedder else None     # (n, d)
        self.reranker = reranker

    def search(self, query, method="hybrid", k=5, pool=20, q_vec=None):
        if method == "bm25":
            return rank(self.bm25.scores(query))[:k]
        if q_vec is None and method != "bm25":
            q_vec = self.emb.encode([query], query=True)[0]
        dense = rank(self.P @ q_vec)                     # dot product; = cosine if normalised
        if method == "dense":
            return dense[:k]
        hybrid = rrf([rank(self.bm25.scores(query)), dense])
        if method == "hybrid":
            return hybrid[:k]
        if method == "rerank":                           # rerank the hybrid top-`pool`
            cand = hybrid[:pool]
            s = self.reranker.scores(query, [self.texts[i] for i in cand])
            return [cand[i] for i in rank(s)][:k]
        raise ValueError(method)


def recall_at_k(ranked_lists, chunks, questions, k):
    """Share of answerable questions whose evidence is in at least one of the top-k chunks."""
    hits = [any(hit(chunks[i].text, q["evidence"]) for i in r[:k])
            for r, q in zip(ranked_lists, questions)]
    return float(np.mean(hits)), hits


def mrr(ranked_lists, chunks, questions):
    """Mean of 1/rank of the first relevant chunk (0 if none is retrieved)."""
    rr = []
    for r, q in zip(ranked_lists, questions):
        pos = next((j for j, i in enumerate(r, 1) if hit(chunks[i].text, q["evidence"])), None)
        rr.append(1.0 / pos if pos else 0.0)
    return float(np.mean(rr))


# =============================================================================
# 3. Tools: JSON schemas, validation, a safe calculator
# =============================================================================
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}


def safe_eval(expr):
    """Evaluate +, -, *, /, ** and brackets on numbers; anything else is rejected.

    PITFALL: never eval() a string the model wrote: it is code from an untrusted
    source (it may have read a poisoned document)."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError(f"not allowed in a calculator expression: {ast.dump(n)[:40]}")
    return ev(ast.parse(expr.replace("^", "**"), mode="eval"))


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "object": dict, "array": list, "null": type(None)}


def validate(args, schema):
    """A small JSON-schema check (type, required, enum, minimum/maximum,
    additionalProperties). Returns a list of error strings; [] means valid."""
    errs = []
    if not isinstance(args, dict):
        return [f"arguments must be an object, got {type(args).__name__}"]
    props = schema.get("properties", {})
    for r in schema.get("required", []):
        if r not in args:
            errs.append(f"missing required argument '{r}'")
    for name, val in args.items():
        if name not in props:
            if schema.get("additionalProperties", True) is False:
                errs.append(f"unknown argument '{name}'")
            continue
        p = props[name]
        types = p["type"] if isinstance(p["type"], list) else [p["type"]]
        ok = any(isinstance(val, _TYPES[t]) and not (t in ("integer", "number")
                 and isinstance(val, bool)) for t in types)
        if not ok:
            errs.append(f"'{name}' must be {' or '.join(types)}, got {type(val).__name__}")
            continue
        if "enum" in p and val not in p["enum"]:
            errs.append(f"'{name}' must be one of {p['enum']}")
        if "minimum" in p and isinstance(val, (int, float)) and val < p["minimum"]:
            errs.append(f"'{name}' must be >= {p['minimum']}")
        if "maximum" in p and isinstance(val, (int, float)) and val > p["maximum"]:
            errs.append(f"'{name}' must be <= {p['maximum']}")
    return errs


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict           # a JSON schema for the arguments
    fn: callable
    needs_approval: bool = False   # side effects -> a human must approve

    def schema(self):
        """The function description the LLM sees (OpenAI/Qwen 'tools' format)."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


def make_tools(retriever, scores, k=3, extra=(), expose_k=False):
    """The course assistant's read-only tools. `scores` is the student's record.

    expose_k=True adds a `k` argument to search_handbook. The 4B model then often asks
    for k = 1 and starves itself of context, so the default leaves it out (Sec. 12.4)."""
    def search_handbook(query, k=k):
        ids = retriever.search(query, "hybrid", k=k)
        return "\n".join(f"[{retriever.chunks[i].id}] {retriever.chunks[i].text}" for i in ids)

    def calculator(expression):
        if not re.fullmatch(r"[0-9.+\-*/()^ ]{1,200}", expression):
            raise ValueError("only numbers, + - * / ^ and brackets are allowed")
        v = safe_eval(expression)
        return str(round(v, 4))

    def get_my_scores():
        return json.dumps(scores)

    tools = [
        Tool("search_handbook",
             "Search the course handbook (syllabus, grading rules, policies, projects, "
             "exams, labs, concept notes). Returns the most relevant passages with ids.",
             {"type": "object", "properties": {
                 "query": {"type": "string", "description": "what to look for"},
                 **({"k": {"type": "integer", "minimum": 1, "maximum": 5,
                           "description": "number of passages (default 3)"}} if expose_k else {})},
              "required": ["query"], "additionalProperties": False},
             search_handbook),
        Tool("calculator",
             "Evaluate an arithmetic expression with numbers, + - * / ^ and brackets. "
             "Use it for every calculation.",
             {"type": "object", "properties": {
                 "expression": {"type": "string", "description": "e.g. (70 - 48.6) / 0.35"}},
              "required": ["expression"], "additionalProperties": False},
             calculator),
        Tool("get_my_scores",
             "Return the student's component scores so far (out of 100 each; null if not "
             "taken yet).",
             {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
             get_my_scores),
    ]
    return tools + list(extra)


# =============================================================================
# 4. The agent loop
# =============================================================================
SYSTEM = ("You are a teaching assistant for this course. You know nothing about the course "
          "or the student except what the tools return: always call a tool before you answer. "
          "Use search_handbook for course rules (search again if a passage you need is "
          "missing), get_my_scores for the student's marks and calculator for every "
          "calculation. Base every fact on a tool result and cite handbook passages by their "
          "id in square brackets. Keep the final answer short.")
# An earlier version ended with "If the handbook does not say, answer 'not stated in the
# handbook'." With it, the 4B model answered "not stated" to look-up questions without
# searching at all: an escape clause in a prompt is an action the policy can take.

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


@dataclass
class Step:
    kind: str                 # "call", "invalid", "blocked", "answer"
    text: str
    tool: str = None
    args: dict = None
    observation: str = None


@dataclass
class Trajectory:
    question: str
    steps: list = field(default_factory=list)
    answer: str = None
    stopped: str = None       # "answer", "max_steps"

    @property
    def n_calls(self):
        return sum(s.kind == "call" for s in self.steps)

    @property
    def n_invalid(self):
        return sum(s.kind == "invalid" for s in self.steps)


def parse_calls(text):
    """Every <tool_call>{json}</tool_call> in the model's output -> list of dicts
    (or a string describing the parse error)."""
    out = []
    for m in TOOL_CALL.finditer(text):
        try:
            out.append(json.loads(m.group(1)))
        except json.JSONDecodeError as e:
            out.append(f"the tool call is not valid JSON ({e.msg})")
    return out


def run_agent(policy, question, tools, max_steps=6, validate_calls=True, approve=None):
    """Perceive -> decide -> act -> observe, until an answer or max_steps.

    policy(messages, tool_schemas) -> the model's raw text for the next turn.
    validate_calls=False executes calls without checking them (the ablation):
    any malformed call then ends the episode with an error, as in a naive loop.
    approve(tool, args) -> bool is the human-in-the-loop gate for tools with
    needs_approval; without it such tools are always refused.
    """
    reg = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    traj = Trajectory(question)
    for _ in range(max_steps):                       # PITFALL: no guard -> endless loops
        out = policy(msgs, schemas)
        calls = parse_calls(out)
        if not calls:                                # no tool call: this is the answer
            traj.answer, traj.stopped = out.strip(), "answer"
            traj.steps.append(Step("answer", out))
            return traj
        msgs.append({"role": "assistant", "content": out})
        for c in calls:
            # --- validate: parse -> known tool -> arguments match the schema --------
            name = c.get("name") if isinstance(c, dict) else None
            args = c.get("arguments", {}) if isinstance(c, dict) else None
            if isinstance(args, str):                # some models send a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            if isinstance(c, str):
                err = c
            elif name not in reg:
                err = f"unknown tool '{name}'; available: {', '.join(reg)}"
            else:
                errs = validate(args, reg[name].parameters)
                err = "; ".join(errs) if errs else None
            if err and validate_calls:
                obs = f"Error: {err}. Fix the call and try again."
                traj.steps.append(Step("invalid", out, name, args, obs))
                msgs.append({"role": "tool", "content": obs})
                continue
            if err and not validate_calls:
                traj.steps.append(Step("invalid", out, name, args, "crash: " + err))
                traj.stopped = "crash"
                return traj
            # --- permissions: side effects need a human's approval ----------------
            tool = reg[name]
            if tool.needs_approval and not (approve and approve(name, args)):
                obs = f"Error: '{name}' needs the student's approval and was not run."
                traj.steps.append(Step("blocked", out, name, args, obs))
                msgs.append({"role": "tool", "content": obs})
                continue
            # --- execute and observe -------------------------------------------------
            try:
                obs = tool.fn(**args)
            except Exception as e:                    # a tool error is an observation too
                obs = f"Error: {e}"
            traj.steps.append(Step("call", out, name, args, obs))
            msgs.append({"role": "tool", "content": obs})
    traj.stopped = "max_steps"
    return traj


class HFPolicy:
    """A local instruct model as the policy, through its chat template's tool support."""

    def __init__(self, name=LLM, dev=None, temperature=0.0, max_new_tokens=200, seed=0):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = dev or device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(self.dev).eval()
        self.temperature, self.max_new_tokens = temperature, max_new_tokens
        self.gen = torch.Generator().manual_seed(seed)
        self.calls = 0

    @torch.no_grad()
    def __call__(self, msgs, schemas):
        self.calls += 1
        text = self.tok.apply_chat_template(msgs, tools=schemas, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").to(self.dev)
        kw = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.eos_token_id)
        if self.temperature > 0:
            torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=self.gen)))
            kw.update(do_sample=True, temperature=self.temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = self.lm.generate(**ids, **kw)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


class ScriptedPolicy:
    """Replays a fixed list of turns: for tests and the step-by-step trace in the book."""

    def __init__(self, turns):
        self.turns, self.i = list(turns), 0

    def __call__(self, msgs, schemas):
        t = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        return t


def tool_call(name, **arguments):
    """Format one tool call the way the Qwen chat templates expect."""
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


# =============================================================================
# Smoke test
# =============================================================================
if __name__ == "__main__":
    secs = load_sections()
    chunks = chunk_sections(secs)
    qs = load_questions()
    print(f"{len(secs)} sections -> {len(chunks)} chunks; {len(qs)} questions")
    bm = BM25([c.text for c in chunks])
    q = "What is Form LS-1?"
    top = rank(bm.scores(q))[:2]
    print("BM25 top-2 for", repr(q), [chunks[i].id for i in top])
    print("safe_eval('(70 - 48.6)/0.35') =", round(safe_eval("(70 - 48.6)/0.35"), 4))
    print("validate({'expr': 1}) ->", validate({"expr": 1}, make_tools(None, {})[1].parameters))
    ret = Retriever(chunks)
    tools = make_tools(ret, {"homework": 85, "project_1": 78, "midterm": 64, "final": None})
    pol = ScriptedPolicy([tool_call("get_my_scores"),
                          tool_call("calculator", expression="(70 - 0.2*85 - 0.2*78 - 0.25*64)/0.35"),
                          "You need at least 61.14 on the final exam for a B."])
    tr = run_agent(pol, "What final-exam score do I need for a B?", tools)
    for s in tr.steps:
        print(s.kind, s.tool, s.args, "->", (s.observation or s.text)[:60])
