#!/usr/bin/env python3
"""Decode benchmark for an OpenAI-compatible endpoint. Run on spark3. Usage: bench.py <base_url> <model> [keyfile]
Measures: 1 stream, 4 concurrent, 16 concurrent. temperature 0, 400 new tokens, short prompt (so latency ~ decode).
Reports per-stream tok/s (completion_tokens / wall) and aggregate. Prompts differ per stream to avoid prefix-cache wins."""
import json, sys, time, threading, urllib.request

base, model = sys.argv[1], sys.argv[2]
key = open(sys.argv[3]).read().strip() if len(sys.argv) > 3 else None
TOPICS = ["the history of the printing press", "how a transistor works", "the water cycle", "why the sky is blue",
          "how vaccines train the immune system", "the causes of the French Revolution", "how GPS determines position",
          "the life cycle of a star", "how compilers optimize loops", "plate tectonics", "how bridges carry load",
          "the invention of the telephone", "how neural networks learn", "photosynthesis", "the Silk Road",
          "how a refrigerator works"]

def one(i, out, n_tok=400):
    body = {"model": model, "temperature": 0, "max_tokens": n_tok,
            "messages": [{"role": "user", "content": f"Write a long, detailed explanation of {TOPICS[i % len(TOPICS)]}. Do not stop early."}]}
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), h)
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
        out[i] = (r["usage"]["completion_tokens"], time.time() - t)
    except Exception as e:
        out[i] = (0, time.time() - t, str(e)[:80])

def run(n):
    out = {}
    ths = [threading.Thread(target=one, args=(i, out)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    toks = sum(v[0] for v in out.values())
    per = [v[0] / v[1] for v in out.values() if v[0]]
    errs = [v[2] for v in out.values() if len(v) > 2]
    return n, toks, wall, (sum(per) / len(per) if per else 0), toks / wall, errs

one(99, {})  # warm
print(f"{'streams':>7} {'tokens':>7} {'wall_s':>7} {'per-stream tok/s':>17} {'aggregate tok/s':>16}")
for n in (1, 1, 4, 16):
    n, toks, wall, per, agg, errs = run(n)
    print(f"{n:>7} {toks:>7} {wall:>7.1f} {per:>17.1f} {agg:>16.1f}  {'ERR ' + str(errs[:1]) if errs else ''}")
