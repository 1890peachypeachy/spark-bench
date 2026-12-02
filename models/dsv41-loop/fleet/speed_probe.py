#!/usr/bin/env python3
"""Single-stream + small-concurrency speed probe for an OpenAI-compatible server (stdlib only).

Works identically on vLLM (deepseek_v41) and Pico v2 by explicitly passing both
chat_template_kwargs.{enable_thinking,thinking} and reasoning_effort.
"""
import argparse, json, threading, time, urllib.request

FILLER = ("The quick brown fox jumps over the lazy dog while a distributed system quietly reconciles its state across "
          "four nodes connected by a lossless fabric. ")


def stream(server, model, prompt, max_tokens, think=False, api_key="EMPTY"):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": bool(think), "thinking": bool(think)},
        "reasoning_effort": "high" if think else "none",
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers)
    t0 = time.perf_counter(); first = None; usage = None; chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    chunks += 1
                    if first is None:
                        first = time.perf_counter()
    t1 = time.perf_counter()
    ct = (usage or {}).get("completion_tokens") or chunks
    pt = (usage or {}).get("prompt_tokens")
    ttft = (first - t0) if first else None
    dec = (ct - 1) / (t1 - first) if first and ct and ct > 1 and t1 > first else None
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": ttft, "decode_tok_s": dec, "total_s": t1 - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    res = {"warmup": None, "decode": [], "prefill": [], "c4": None, "think": a.think}
    res["warmup"] = stream(a.server, a.model, "Say hello in five words.", 32, think=a.think, api_key=a.api_key)
    print("warmup", json.dumps(res["warmup"]), flush=True)
    story = "Write a long, detailed technical explanation of how a B-tree works, covering insertion, deletion and rebalancing."
    for i in range(3):
        r = stream(a.server, a.model, story, 512, think=a.think, api_key=a.api_key); res["decode"].append(r)
        print("decode", i, json.dumps(r), flush=True)
    for reps in (60, 240, 480):
        prompt = (FILLER * reps) + "\nSummarize the above in one sentence."
        r = stream(a.server, a.model, prompt, 16, think=a.think, api_key=a.api_key); r["reps"] = reps; res["prefill"].append(r)
        print("prefill", json.dumps(r), flush=True)
    outs = []; t0 = time.perf_counter()
    def w():
        outs.append(stream(a.server, a.model, story, 256, think=a.think, api_key=a.api_key))
    th = [threading.Thread(target=w) for _ in range(4)]
    [t.start() for t in th]; [t.join() for t in th]
    wall = time.perf_counter() - t0
    tot = sum(o["completion_tokens"] or 0 for o in outs)
    res["c4"] = {"wall_s": wall, "total_completion_tokens": tot, "agg_tok_s": tot / wall, "per_stream": outs}
    print("c4", json.dumps({k: v for k, v in res["c4"].items() if k != "per_stream"}), flush=True)
    d = [x["decode_tok_s"] for x in res["decode"] if x["decode_tok_s"]]
    res["summary"] = {
        "decode_tok_s_mean": sum(d) / len(d) if d else None,
        "c4_agg_tok_s": res["c4"]["agg_tok_s"],
        "prefill_tok_s": [(x["prompt_tokens"], (x["prompt_tokens"] / x["ttft_s"]) if x["ttft_s"] and x["prompt_tokens"] else None) for x in res["prefill"]],
    }
    json.dump(res, open(a.out, "w"), indent=1)
    print("SUMMARY", json.dumps(res["summary"]), flush=True)


if __name__ == "__main__":
    main()
