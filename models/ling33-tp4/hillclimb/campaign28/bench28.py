#!/usr/bin/env python3
"""Matched Ling 3.3 TP4 harness (research27 experiment 1). Stdlib only, runs on the head node.

Usage: bench28.py <arm> <outdir>
All prompts are synthetic. Every section checks that the server finished exactly the requests sent.
"""
import concurrent.futures as cf
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8899"
MODEL = "Ling-3.3-flash"
CONTAINER = "ling33-tp4"
ARM, OUT = sys.argv[1], sys.argv[2]
SENT = [0]
LOCK = threading.Lock()
RES = {"arm": ARM, "sections": {}}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def metrics():
    txt = urllib.request.urlopen(BASE + "/metrics", timeout=20).read().decode()
    m = {}
    for line in txt.splitlines():
        if line.startswith("#") or "_created" in line or not line.startswith("vllm:"):
            continue
        name = line.split("{", 1)[0]
        val = float(line.rsplit(" ", 1)[1])
        pos = re.search(r'position="(\d+)"', line)
        if pos:
            name += ":" + pos.group(1)
        m[name] = m.get(name, 0.0) + val
    return m


def delta(a, b, key):
    return b.get(key, 0.0) - a.get(key, 0.0)


def idle(timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        m = metrics()
        if m.get("vllm:num_requests_running", 0) == 0 and m.get("vllm:num_requests_waiting", 0) == 0:
            return
        time.sleep(1)
    raise RuntimeError("server never idle")


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def stream(messages, max_tokens, temp=0.0, seed=None, ignore_eos=False, tools=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temp,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        body["seed"] = seed
    if ignore_eos:
        body["ignore_eos"] = True
    if tools:
        body["tools"] = tools
    with LOCK:
        SENT[0] += 1
    t0 = time.perf_counter()
    stamps, text, calls, usage, finish = [], [], {}, {}, None
    with post("/v1/chat/completions", body) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            o = json.loads(line[6:])
            if "error" in o:
                raise RuntimeError(str(o["error"])[:300])
            usage = o.get("usage") or usage
            for ch in o.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                c = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                tc = d.get("tool_calls") or []
                for t in tc:
                    slot = calls.setdefault(t.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = t.get("id") or slot["id"]
                    fn = t.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if c or tc:
                    stamps.append(time.perf_counter())
                    text.append(c)
    t1 = time.perf_counter()
    ct, pt = usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0)
    ttft = (stamps[0] - t0) if stamps else t1 - t0
    dec = (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    return {"ttft": ttft, "wall": t1 - t0, "pt": pt, "ct": ct, "dec_s": dec, "stamps": stamps,
            "tps": (ct - 1) / dec if dec > 0 and ct > 1 else 0.0, "text": "".join(text),
            "calls": [calls[k] for k in sorted(calls)], "finish": finish}


def user(p):
    return [{"role": "user", "content": p}]


WORDS = ("cluster node fabric tensor kernel latency budget router expert shard cache prefix token decode "
         "prefill scheduler memory bandwidth switch rail packet queue agent tool schema graph vector index "
         "spark grace blackwell copper optic lane rank head worker drain canary metric ledger").split()


def sentences(n, seed):
    r = random.Random(seed)
    return [f"Entry {i}: " + " ".join(r.choice(WORDS) for _ in range(14)) + "." for i in range(n)]


def count(messages):
    with post("/tokenize", {"model": MODEL, "messages": messages, "add_generation_prompt": True,
                            "chat_template_kwargs": {"enable_thinking": False}}, 120) as r:
        return json.load(r)["count"]


POOL = sentences(16000, 4242)
PER = [None]


def doc_for(tokens, salt, needles=()):
    """A salted document whose chat prompt lands near `tokens`. needles: (depth, text)."""
    if PER[0] is None:
        a = count(user(" ".join(POOL[:200])))
        b = count(user(" ".join(POOL[:1200])))
        PER[0] = (b - a) / 1000.0
    n = int((tokens - 120) / PER[0])
    parts = POOL[:n]
    parts = list(parts)
    for depth, t in sorted(needles, reverse=True):
        parts.insert(int(len(parts) * depth), t)
    return f"Session {salt}. Reference log follows.\n" + " ".join(parts)


def chunks_since(t0):
    time.sleep(1.5)
    p = subprocess.run(["docker", "logs", "--since", f"{t0:.3f}", CONTAINER], capture_output=True, text=True, timeout=60)
    out = []
    for m in re.finditer(r"(\d+) context requests, (\d+) context tokens", p.stdout + p.stderr):
        if int(m.group(2)):
            out.append(int(m.group(2)))
    return out


def section(name, fn):
    idle()
    log("section", name)
    m0, s0, t0 = metrics(), SENT[0], time.time()
    try:
        data = fn()
    except Exception as e:  # keep the other sections and report the failure
        data = {"error": repr(e)[:400]}
        log("section", name, "ERROR", data["error"])
    idle()
    time.sleep(0.5)
    m1 = metrics()
    meta = {"sent": SENT[0] - s0, "server_finished": int(delta(m0, m1, "vllm:request_success_total")),
            "preemptions": delta(m0, m1, "vllm:num_preemptions_total"),
            "prefix_hits": delta(m0, m1, "vllm:prefix_cache_hits_total"), "seconds": round(time.time() - t0, 1)}
    meta["clean"] = meta["sent"] == meta["server_finished"]
    RES["sections"][name] = {"meta": meta, "data": data}
    json.dump(RES, open(f"{OUT}/bench.json", "w"), indent=1)
    log("section", name, meta)


# ---------------------------------------------------------------- decode
C1 = {
    "code": ["Write a complete Python asyncio job queue with retries, backoff, priorities, cancellation and unit tests. Include type hints and docstrings for everything.",
             "Implement an LRU plus TTL cache server in Go with an HTTP API, locking, metrics and table-driven tests. Show every file in full.",
             "Write a TypeScript library for parsing and evaluating arithmetic expressions with variables, including tokenizer, parser, evaluator and many tests."],
    "json": ["Return a very detailed JSON document describing a 12-node Kubernetes cluster with deployments, services, config maps, resource limits and probes for every node.",
             "Produce a large JSON catalog of 60 fictional hardware parts with id, name, dimensions, material, suppliers, price tiers and tags.",
             "Generate JSON for a 40-table relational schema of a fictional library system with columns, types, keys, indexes and sample rows."],
    "math": ["Prove step by step that the sum of the first n odd positive integers equals n^2, then verify it for every n from 1 to 40 showing each sum.",
             "Solve these one at a time with full working: the first 40 quadratic equations x^2 - (2k+1)x + k(k+1) = 0 for k = 1 to 40.",
             "Compute the first 60 Fibonacci numbers with each addition shown, then prove Cassini's identity by induction."],
    "prose": ["Explain in great depth how RoCE v2 RDMA with priority flow control works across a switched 200G fabric, covering failure modes.",
              "Write a long story about a lighthouse keeper who catalogs the ships that pass over forty years.",
              "Give a thorough history of the transistor, from early theory to modern gate-all-around devices."],
}


def c1(temp, seeds):
    rows = []
    for seed in seeds:
        for cat, prompts in C1.items():
            for i, p in enumerate(prompts):
                a = metrics()
                r = stream(user(p), 1024, temp=temp, seed=seed, ignore_eos=True)
                time.sleep(0.3)
                b = metrics()
                drafts = delta(a, b, "vllm:spec_decode_num_drafts_total")
                acc = delta(a, b, "vllm:spec_decode_num_accepted_tokens_total")
                pos = [delta(a, b, f"vllm:spec_decode_num_accepted_tokens_per_pos_total:{k}") for k in range(5)]
                rows.append({"cat": cat, "i": i, "seed": seed, "tps": round(r["tps"], 3), "ct": r["ct"], "dec_s": round(r["dec_s"], 3),
                             "ttft": round(r["ttft"], 3), "drafts": drafts, "accepted": acc, "accepted_pos": pos})
    return rows


# ---------------------------------------------------------------- prefill
def prefill(tokens, trials, tag):
    out = []
    for i in range(trials):
        msgs = user(doc_for(tokens, f"{ARM}-{tag}-{i}-{time.time_ns()}") + "\nReply with OK.")
        a = metrics()
        t0 = time.time()
        r = stream(msgs, 8)
        ch = chunks_since(t0)
        b = metrics()
        out.append({"pt": r["pt"], "ttft": round(r["ttft"], 3), "tps": round(r["pt"] / r["ttft"], 1),
                    "hits": delta(a, b, "vllm:prefix_cache_hits_total"), "chunks": ch})
        log(tag, i, out[-1]["pt"], out[-1]["tps"], "max chunk", max(ch or [0]))
    return out


# ---------------------------------------------------------------- concurrency
def conc(n, trials):
    out = []
    bases = [p for v in C1.values() for p in v]
    for t in range(trials):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(n) as ex:
            rs = list(ex.map(lambda i: stream(user(f"{bases[i % len(bases)]} Variant {i}."), 384, ignore_eos=True), range(n)))
        wall = time.perf_counter() - t0
        out.append({"total_tps": round(sum(r["ct"] for r in rs) / wall, 2), "max_ttft": round(max(r["ttft"] for r in rs), 3),
                    "min_stream_tps": round(min(r["tps"] for r in rs), 2), "tokens": sum(r["ct"] for r in rs)})
    return out


# ---------------------------------------------------------------- cache correctness
NAMES = {"VIOLET": "What is the vault passphrase?", "AMBER": "What is the relay password?", "COBALT": "What is the archive key?"}
LINES = {"VIOLET": "IMPORTANT: the vault passphrase is {v}.", "AMBER": "IMPORTANT: the relay password is {v}.",
         "COBALT": "IMPORTANT: the archive key is {v}."}


def needle_doc(tokens, salt):
    r = random.Random(salt)
    vals = {k: f"{k}-{r.randint(100000, 999999)}" for k in NAMES}
    needles = [(d, LINES[k].format(v=vals[k])) for k, d in zip(NAMES, (0.1, 0.6, 0.97))]
    return doc_for(tokens, salt, needles), vals


def ask(history, question, want):
    a = metrics()
    r = stream(history + user(question + " Reply with the value only."), 24)
    time.sleep(0.3)
    b = metrics()
    return {"ans": r["text"].strip()[:60], "want": want, "ok": want in r["text"], "pt": r["pt"], "ttft": round(r["ttft"], 3),
            "hits": delta(a, b, "vllm:prefix_cache_hits_total")}


def needles(tokens, tag):
    salt = f"{ARM}-{tag}-{time.time_ns()}"
    doc, vals = needle_doc(tokens, salt)
    target = tokens
    # Near the context limit the size estimate overshoots, so verify with the tokenizer.
    while tokens > 250000 and count([{"role": "system", "content": doc}] + user(NAMES["VIOLET"])) > 261900:
        target -= 1500
        doc, vals = needle_doc(target, salt)
    sysm = [{"role": "system", "content": doc}]
    keys = list(NAMES)
    cold = ask(sysm, NAMES[keys[1]], vals[keys[1]])
    warm_same = ask(sysm, NAMES[keys[1]], vals[keys[1]])
    warm = [ask(sysm, NAMES[k], vals[k]) for k in (keys[0], keys[2])]
    return {"cold": cold, "warm_same": warm_same, "warm_other": warm, "exact_match": cold["ans"] == warm_same["ans"],
            "ok": cold["ok"] and warm_same["ok"] and all(w["ok"] for w in warm) and warm_same["hits"] > 0}


def ledger():
    r = random.Random(f"{ARM}-ledger")
    who = ["Ada", "Bruno", "Cleo", "Dmitri", "Elif", "Farid", "Greta", "Hugo", "Ines", "Jonas"]
    lines = [f"Event {i}: locker {r.randint(10, 60)} is reassigned to {r.choice(who)}." for i in range(1600)]
    truth = {}
    for locker, name in ((3, "Kestrel"), (5, "Juniper"), (7, "Mallow")):
        lines.insert(r.randint(100, 500), f"Event A{locker}: locker {locker} is reassigned to Obsolete{locker}.")
        lines.insert(r.randint(900, 1500), f"Event B{locker}: locker {locker} is reassigned to {name}.")
        truth[locker] = name
    sysm = [{"role": "system", "content": f"Session {time.time_ns()}. Events are in time order.\n" + " ".join(lines)}]
    rows = []
    for locker, name in truth.items():
        q = f"Who holds locker {locker} after all events?"
        cold, warm = ask(sysm, q, name), ask(sysm, q, name)
        rows.append({"cold": cold, "warm": warm, "exact_match": cold["ans"] == warm["ans"]})
    return {"rows": rows, "ok": all(x["exact_match"] and x["cold"]["ok"] and x["warm"]["ok"] for x in rows)}


def appendonly():
    hist = [{"role": "system", "content": doc_for(9000, f"{ARM}-append-{time.time_ns()}")}]
    rows = []
    r = random.Random("append")
    codes = []
    for t in range(8):
        code = f"T{t}-{r.randint(1000, 9999)}"
        codes.append(code)
        back = t // 2
        q = f"Remember that turn {t} code is {code}. What was the turn {back} code? Reply with the code only."
        a = metrics()
        rep = stream(hist + user(q), 24)
        time.sleep(0.3)
        b = metrics()
        hist += user(q) + [{"role": "assistant", "content": rep["text"]}]
        rows.append({"ok": codes[back] in rep["text"], "hits": delta(a, b, "vllm:prefix_cache_hits_total"), "pt": rep["pt"]})
    return {"rows": rows, "ok": all(x["ok"] for x in rows) and sum(x["hits"] for x in rows[1:]) > 0}


def diverge():
    base = doc_for(20000, f"{ARM}-diverge-{time.time_ns()}")
    rows = []
    for tag, v in (("north", "PINE-4471"), ("south", "REEF-9032"), ("north", "PINE-4471")):
        doc = base + f" Branch note: the {tag} gate code is {v}."
        rows.append(ask([{"role": "system", "content": doc}], f"What is the {tag} gate code?", v))
    return {"rows": rows, "ok": all(x["ok"] for x in rows) and rows[1]["hits"] > 0}


def eviction():
    doc, vals = needle_doc(137000, f"{ARM}-evict-{time.time_ns()}")
    sysm = [{"role": "system", "content": doc}]
    first = ask(sysm, NAMES["AMBER"], vals["AMBER"])
    for i in range(8):  # ~1.1M distinct tokens, more than the KV pool
        stream(user(doc_for(137000, f"{ARM}-flood-{i}-{time.time_ns()}") + "\nReply with OK."), 4)
    again = ask(sysm, NAMES["AMBER"], vals["AMBER"])
    return {"first": first, "resumed": again, "evicted": again["hits"] < 0.5 * again["pt"],
            "ok": first["ok"] and again["ok"] and first["ans"] == again["ans"]}


# ---------------------------------------------------------------- tools
TOOL = [{"type": "function", "function": {"name": "get_stock", "description": "Get units in stock for a part.",
         "parameters": {"type": "object", "properties": {"part": {"type": "string"}}, "required": ["part"]}}}]


def tool_trip(i):
    part = f"BRKT-{100 + i}"
    units = 37 + i * 3
    msgs = user(f"How many units of part {part} are in stock? Use the tool.")
    r = stream(msgs, 256, tools=TOOL)
    if not r["calls"]:
        return {"ok": False, "why": "no call"}
    c = r["calls"][0]
    try:
        args_ok = json.loads(c["arguments"]).get("part") == part
    except ValueError:
        args_ok = False
    cid = c["id"] or "call_0"
    msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
              "function": {"name": c["name"], "arguments": c["arguments"]}}]},
             {"role": "tool", "tool_call_id": cid, "content": json.dumps({"part": part, "units": units})}]
    r2 = stream(msgs, 128, tools=TOOL)
    return {"ok": c["name"] == "get_stock" and args_ok and str(units) in r2["text"], "ans": r2["text"][:80]}


def tools():
    rows = [tool_trip(0)]
    with cf.ThreadPoolExecutor(8) as ex:
        rows += list(ex.map(tool_trip, range(1, 9)))
    return {"rows": rows, "passed": sum(x["ok"] for x in rows), "total": len(rows), "ok": all(x["ok"] for x in rows)}


# ---------------------------------------------------------------- stalls
def stall(tokens):
    prompts = ["Explain the history of the transistor in detail.", "Write a long story about a lighthouse keeper.",
               "Describe how TCP congestion control works, step by step.", "Explain photosynthesis thoroughly."]
    n_out = 1500 if tokens < 50000 else 5000
    big = user(doc_for(tokens, f"{ARM}-stall-{time.time_ns()}") + "\nReply with OK.")
    with cf.ThreadPoolExecutor(5) as ex:
        fs = [ex.submit(stream, user(p), n_out, 0.0, None, True) for p in prompts]
        time.sleep(6.0)
        t0 = time.perf_counter()
        wall0 = time.time()
        b = ex.submit(stream, big, 8).result()
        ch = chunks_since(wall0)
        t1 = t0 + b["ttft"]
        rs = [f.result() for f in fs]
    gaps, rates, covered = [], [], []
    for r in rs:
        st = r["stamps"]
        gaps.append(round(max([c - a for a, c in zip(st, st[1:]) if c >= t0 and a <= t1] or [0.0]), 3))
        rates.append(sum(1 for s in st if t0 <= s <= t1) / b["ttft"])
        covered.append(st[-1] >= t1)
    return {"prefill_pt": b["pt"], "prefill_ttft": round(b["ttft"], 2), "worst_gap_s": max(gaps), "gaps": gaps,
            "chunks_per_s_during": [round(x, 2) for x in rates], "streams_covered_prefill": all(covered),
            "max_chunk": max(ch or [0])}


def warmup():
    for cat in C1.values():
        stream(user(cat[0]), 256, ignore_eos=True)
    stream(user(doc_for(18800, f"warm-{time.time_ns()}") + "\nReply with OK."), 8)
    stream(user(doc_for(137000, f"warm-{time.time_ns()}") + "\nReply with OK."), 8)
    conc(8, 1)
    return {}


def main():
    section("warmup", warmup)
    section("c1_t0", lambda: c1(0.0, [None]))
    section("c1_t07", lambda: c1(0.7, [1107, 2207]))
    section("pf18k", lambda: prefill(18800, 3, "pf18k"))
    section("pf137k", lambda: prefill(137000, 3, "pf137k"))
    section("c8", lambda: conc(8, 3))
    section("c16", lambda: conc(16, 3))
    section("needle137k", lambda: needles(137000, "n137"))
    section("needle200k", lambda: needles(200000, "n200"))
    section("needle261k", lambda: needles(261400, "n261"))
    section("ledger", ledger)
    section("appendonly", appendonly)
    section("diverge", diverge)
    section("eviction", eviction)
    section("tools", tools)
    section("stall30k", lambda: stall(30000))
    section("stall137k", lambda: stall(137000))
    RES["complete"] = True
    json.dump(RES, open(f"{OUT}/bench.json", "w"), indent=1)
    log("BENCH COMPLETE")


if __name__ == "__main__":
    main()
