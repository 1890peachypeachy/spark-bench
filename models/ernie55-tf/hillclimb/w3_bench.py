#!/usr/bin/env python3
"""Wave-3 benchmark and correctness gate for ERNIE-5.5-Flash-Preview.

Harness copy of /var/tmp/ernie55/w3_bench.py: identical except that EXP_URL picks the server
(default http://127.0.0.1:8888, production), so isolated experiment servers can be gated."""
import argparse, os, concurrent.futures, json, random, statistics, string, sys, time, urllib.request, uuid

URL = os.environ.get("EXP_URL", "http://127.0.0.1:8888").rstrip("/") + "/v1/chat/completions"
MODEL = "GLM-5.3-Flash-EXL3"

def post_stream(payload, timeout=300):
    payload = dict(payload, model=MODEL, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    content, reasoning, tool_calls = [], [], {}
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            cc = delta.get("content")
            tc = delta.get("tool_calls")
            if (rc or cc or tc) and t_first is None:
                t_first = time.perf_counter()
            if rc:
                reasoning.append(rc)
            if cc:
                content.append(cc)
            if tc:
                for item in tc:
                    idx = item.get("index", 0)
                    cur = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if item.get("id"):
                        cur["id"] = item["id"]
                    fn = item.get("function") or {}
                    if fn.get("name"):
                        cur["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["arguments"] += fn["arguments"]
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_t = (t_end - t_first) if t_first else 0.0
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_tps = (ctok - 1) / gen_t if (ctok > 1 and gen_t > 0) else 0.0
    return {
        "ptok": ptok, "cached": cached, "ctok": ctok, "ttft": ttft, "gen_t": gen_t,
        "total_t": t_end - t0, "dec_tps": dec_tps,
        "content": "".join(content), "reasoning": "".join(reasoning),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
    }

def make_doc(approx_words, seed_tag):
    WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
             "candle forest mirror thunder copper meadow lantern").split()
    rng = random.Random(seed_tag)
    words = [rng.choice(WORDS) for _ in range(approx_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(3)]
    for i, c in enumerate(codes):
        words.insert(int(len(words) * (i + 1) / 4), f". Secret code {i+1} is {c}.")
    return f"[bench {seed_tag}] " + " ".join(words), codes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Skip cold 66K / warm 66K+3312")
    ap.add_argument("--only", default="", help="Comma list: gate,c1,c2,cold12k,cold66k,warm450,warm3312")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    run = lambda k: (only is None or k in only)

    _ = post_stream({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32, "temperature": 0.0})

    if run("gate"):
        r = post_stream({"messages": [{"role": "user", "content": "Compute 17 * 23. Reply with just the number."}], "max_tokens": 512, "temperature": 0.0})
        ok_math = "391" in r["content"]
        print(f"GATE 17*23: ok={ok_math} ans={r['content'].strip()!r} (ptok={r['ptok']} ctok={r['ctok']} ttft={r['ttft']:.2f}s)", flush=True)
        assert ok_math, f"17*23 failed: {r['content']}"

        rt = post_stream({
            "messages": [{"role": "user", "content": "Call both tools in parallel right now: get_weather for Tokyo in celsius, and search_files in /var/tmp matching *.log."}],
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city", "unit"]}}},
                {"type": "function", "function": {"name": "search_files", "description": "Search files", "parameters": {"type": "object", "properties": {"dir": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["dir", "pattern"]}}},
            ],
            "max_tokens": 1024, "temperature": 0.0,
        })
        tcs = rt["tool_calls"]
        parsed = []
        ok_tools = len(tcs) == 2
        for tc in tcs:
            try:
                a = json.loads(tc["arguments"])
                parsed.append((tc["name"], a))
            except Exception:
                ok_tools = False
        if ok_tools:
            names = {p[0] for p in parsed}
            ok_tools = names == {"get_weather", "search_files"}
            for nm, a in parsed:
                if nm == "get_weather":
                    ok_tools = ok_tools and "tokyo" in str(a.get("city", "")).lower() and a.get("unit") == "c"
                if nm == "search_files":
                    ok_tools = ok_tools and "/var/tmp" in str(a.get("dir", "")) and "*.log" in str(a.get("pattern", ""))
        print(f"GATE tools: ok={ok_tools} calls={parsed}", flush=True)
        assert ok_tools, f"Parallel tool calling failed: {tcs}"

    if run("c1"):
        prose_p = "Explain in detail how lossless RoCE v2 with PFC and ECN reduces tail latency in distributed tensor-parallel LLM inference."
        reps = []
        for i in range(3):
            r = post_stream({"messages": [{"role": "user", "content": prose_p}], "max_tokens": 512, "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": False}})
            reps.append(r["dec_tps"])
        print(f"C1 decode: median={statistics.median(reps):.2f} tok/s reps={[round(x,2) for x in reps]}", flush=True)

    if run("c2"):
        p0 = f"[{uuid.uuid4().hex[:6]}] Explain how RoCE v2 congestion control works in 400 words."
        p1 = f"[{uuid.uuid4().hex[:6]}] Write a Python LRU cache with O(1) get and put and tests."
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(post_stream, {"messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": False}}) for p in (p0, p1)]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot = sum(x["ctok"] for x in res)
        print(f"C2 decode: agg_wall={tot/wall:.2f} tok/s per={[round(x['dec_tps'],2) for x in res]} ctok={[x['ctok'] for x in res]} wall={wall:.2f}s", flush=True)

    if run("cold12k"):
        doc12, _ = make_doc(11900, f"c12k-{uuid.uuid4().hex[:8]}")
        r = post_stream({"messages": [{"role": "user", "content": doc12 + "\nSummarize in one sentence."}], "max_tokens": 64, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
        print(f"COLD 12K: ptok={r['ptok']} ttft={r['ttft']:.3f}s ({r['ptok']/r['ttft']:.1f} tok/s) dec={r['dec_tps']:.1f}", flush=True)

    if run("cold66k") or run("warm450") or run("warm3312"):
        tag = uuid.uuid4().hex[:8]
        doc66, codes = make_doc(65450, f"c66k-{tag}")
        prompt1 = doc66 + "\nList the 3 secret codes from the document above."
        r1 = post_stream({"messages": [{"role": "user", "content": prompt1}], "max_tokens": 128, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
        txt1 = r1["content"] + r1["reasoning"]
        needle1 = all(c in txt1 for c in codes)
        print(f"COLD 66K: ptok={r1['ptok']} ttft={r1['ttft']:.3f}s ({r1['ptok']/r1['ttft']:.1f} tok/s) dec={r1['dec_tps']:.1f} needle={needle1} ({sum(c in txt1 for c in codes)}/3)", flush=True)
        assert needle1, f"Cold 66K needle failed! codes={codes} got={txt1[:200]}"

        if run("warm450"):
            q450_words = " ".join(["review verify inspect confirm"] * 110)
            prompt2 = doc66 + f"\nNow {q450_words}: repeat all 3 secret codes exactly."
            r2 = post_stream({"messages": [{"role": "user", "content": prompt2}], "max_tokens": 128, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
            txt2 = r2["content"] + r2["reasoning"]
            needle2 = all(c in txt2 for c in codes)
            new_tok = r2["ptok"] - r2["cached"]
            print(f"WARM 66K+450: ptok={r2['ptok']} cached={r2['cached']} new={new_tok} ttft={r2['ttft']:.3f}s ({new_tok/r2['ttft']:.1f} new tok/s) dec={r2['dec_tps']:.1f} needle={needle2}", flush=True)
            assert needle2, f"Warm 66K+450 needle failed! codes={codes} got={txt2[:200]}"

        if run("warm3312") and not args.quick:
            q3312_words = " ".join(["analyze evaluate summarize compare"] * 825)
            prompt3 = doc66 + f"\nCarefully {q3312_words}: repeat all 3 secret codes exactly."
            r3 = post_stream({"messages": [{"role": "user", "content": prompt3}], "max_tokens": 128, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
            txt3 = r3["content"] + r3["reasoning"]
            needle3 = all(c in txt3 for c in codes)
            new_tok = r3["ptok"] - r3["cached"]
            print(f"WARM 66K+3312: ptok={r3['ptok']} cached={r3['cached']} new={new_tok} ttft={r3['ttft']:.3f}s ({new_tok/r3['ttft']:.1f} new tok/s) dec={r3['dec_tps']:.1f} needle={needle3}", flush=True)
            assert needle3, f"Warm 66K+3312 needle failed! codes={codes} got={txt3[:200]}"

if __name__ == "__main__":
    main()
