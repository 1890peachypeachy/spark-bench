#!/usr/bin/env python3
"""v13 extended bench for Ling-3.2-flash: long-context decode, needle recall, agent-edit (suffix-friendly),
and decode stall while a cold prefill lands. Stdlib only.
Usage: lc_bench.py <base_url> <label> [model]
"""
import concurrent.futures, json, random, sys, threading, time, urllib.request

BASE = sys.argv[1]; LABEL = sys.argv[2]; MODEL = sys.argv[3] if len(sys.argv) > 3 else "ling-3.2-flash"
rng = random.Random(1234)  # deterministic filler, identical across arms
WORDS = ("cluster node fabric tensor kernel latency budget router expert shard cache prefix token decode "
         "prefill scheduler memory bandwidth switch rail packet queue agent tool schema graph vector index "
         "spark grace blackwell copper optic lane rank head worker drain canary metric ledger").split()


def filler(n_sent, seed):
    r = random.Random(seed)
    out = []
    for i in range(n_sent):
        out.append(f"Entry {i}: " + " ".join(r.choice(WORDS) for _ in range(14)) + ".")
    return " ".join(out)


def stream(messages, max_tokens, temp=0.0, thinking=False, gaps=False):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temp,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; last = None; maxgap = 0.0; stamps = []
    text = []; pt = ct = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            o = json.loads(line[6:])
            if o.get("usage"):
                pt = o["usage"].get("prompt_tokens", 0); ct = o["usage"].get("completion_tokens", 0)
            ch = o.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                c = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                if c:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    elif last is not None:
                        maxgap = max(maxgap, now - last)
                    last = now; stamps.append(now); text.append(c)
    t1 = time.perf_counter()
    gen = max((last or t1) - (t0 + (ttft or 0)), 1e-6)
    return {"ttft": ttft or (t1 - t0), "pt": pt, "ct": ct, "tps": (ct - 1) / gen if ct > 1 else 0.0,
            "maxgap": maxgap, "text": "".join(text), "stamps": stamps, "t0": t0}


from hc_bench import get_metrics
def accepted():
    m=get_metrics()
    return (m["vllm:spec_decode_num_drafts_total"],m["vllm:spec_decode_num_accepted_tokens_total"])
def longctx(n_sent, tag):
    salt = f"{LABEL}-{tag}-{time.time_ns()}"
    doc = filler(n_sent, seed=n_sent)
    # needle at ~60% depth
    cut = int(len(doc) * 0.6); cut = doc.find(". ", cut) + 2
    code = f"{rng.randint(100000, 999999)}"
    doc = doc[:cut] + f"IMPORTANT: the vault passphrase is VIOLET-{code}. " + doc[cut:]
    sysm = {"role": "system", "content": f"Session {salt}. Reference log follows.\n" + doc}
    cold = stream([sysm, {"role": "user", "content": "What is the vault passphrase? Reply with the passphrase only."}], 24)
    ok = f"VIOLET-{code}" in cold["text"]
    # warm turn: same prefix, long decode -> decode speed at long context
    d,a=accepted()
    warm = stream([sysm, {"role": "user", "content": "Write a 300-word essay on why low-latency fabrics matter for distributed inference."}], 384, temp=0.0)
    e,b=accepted()
    return {"drafts":e-d,"accept":round(1+(b-a)/(e-d),3) if e>d else None,"prompt_toks": cold["pt"], "cold_ttft": round(cold["ttft"], 2),
            "cold_pf_tps": round(cold["pt"] / cold["ttft"], 1), "needle_ok": ok,
            "needle_ans": cold["text"].strip()[:40], "warm_ttft": round(warm["ttft"], 2),
            "decode_tps": round(warm["tps"], 2), "decode_toks": warm["ct"]}


def agent_edit():
    src = []
    for i in range(60):
        src.append(f"def handler_{i}(request, ctx):\n    \"\"\"Handle route {i}.\"\"\"\n    user = ctx.users.get(request.user_id)\n"
                   f"    if user is None:\n        return {{'status': 404, 'route': {i}}}\n    payload = request.json()\n"
                   f"    result = ctx.service_{i % 7}.process(user, payload)\n    return {{'status': 200, 'route': {i}, 'data': result}}\n")
    code = "\n".join(src)
    msg = [{"role": "user", "content": "Here is a Python module:\n```python\n" + code + "\n```\n"
            "Return the COMPLETE module unchanged except rename the parameter `ctx` to `context` everywhere. Output only the code."}]
    r = stream(msg, 1500, temp=0.0)
    return {"prompt_toks": r["pt"], "out_toks": r["ct"], "tps": round(r["tps"], 2), "ttft": round(r["ttft"], 2),
            "correct_prefix": "def handler_0(request, context)" in r["text"]}


def stall():
    """4 streams decode 512 tok; at +4s a ~30K cold prefill arrives. Report per-stream max gap during it."""
    prompts = ["Explain the history of the transistor in detail.", "Write a long story about a lighthouse keeper.",
               "Describe how TCP congestion control works, step by step.", "Explain photosynthesis thoroughly."]
    res = {}
    big = filler(1500, seed=777)
    salt = f"{LABEL}-stall-{time.time_ns()}"
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        fs = [ex.submit(stream, [{"role": "user", "content": p}], 512, 0.7) for p in prompts]
        time.sleep(4.0)
        tp0 = time.perf_counter()
        fb = ex.submit(stream, [{"role": "system", "content": f"Session {salt}.\n" + big},
                                {"role": "user", "content": "Reply OK."}], 8)
        b = fb.result(); tp1 = tp0 + b["ttft"]
        rs = [f.result() for f in fs]
    gaps = []
    for r in rs:
        st = r["stamps"]; g = 0.0
        for a, c in zip(st, st[1:]):
            if c >= tp0 and a <= tp1:
                g = max(g, c - a)
        gaps.append(round(g, 3))
    res["prefill_toks"] = b["pt"]; res["prefill_ttft"] = round(b["ttft"], 2)
    res["decode_maxgap_during_prefill_s"] = gaps; res["worst_gap_s"] = max(gaps)
    res["stream_tps"] = [round(r["tps"], 1) for r in rs]
    return res


def main():
    out = {"label": LABEL, "ts": time.strftime("%F %T")}
    out["agent_edit"] = agent_edit(); print(f"[{LABEL}] agent_edit {out['agent_edit']}", flush=True)
    out["ctx32k"] = longctx(1500, "32k"); print(f"[{LABEL}] ctx32k {out['ctx32k']}", flush=True)
    out["ctx80k"] = longctx(3750, "80k"); print(f"[{LABEL}] ctx80k {out['ctx80k']}", flush=True)
    out["ctx128k"] = longctx(6000, "128k"); print(f"[{LABEL}] ctx128k {out['ctx128k']}", flush=True)
    out["stall"] = stall(); print(f"[{LABEL}] stall {out['stall']}", flush=True)
    print("JSON_RESULT:" + json.dumps(out))


if __name__ == "__main__":
    main()
