#!/usr/bin/env python3
"""Head-to-head client. Stdlib only, runs on the serving head against loopback.

harness.py --profile ling|nemo --base http://127.0.0.1:PORT --out DIR [--sections speed,quality,agents,vision] [--reps 3] [--only id,id]
Writes DIR/{speed,quality,agents,vision}.jsonl. Sections already marked done are skipped. Grading is offline (grade.py).
"""
import argparse
import base64
import concurrent.futures as cf
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

sys.dont_write_bytecode = True
import agents
import tasks

# Each model's recommended sampling and default reasoning level.
PROFILES = {
    "ling": {"model": "Ling-3.3-flash", "body": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}},
    "nemo": {"model": "NemoChonk-Flash-422B", "body": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high"}},
}
A = None
LOCK = threading.Lock()


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def stream(messages, max_tokens, tools=None, timeout=1500, seed=None):
    prof = PROFILES[A.profile]
    body = dict(prof["body"], model=prof["model"], messages=messages, max_tokens=max_tokens, stream=True, stream_options={"include_usage": True})
    if tools:
        body["tools"] = tools
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(A.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    text, think, calls, usage, finish, stamps = [], [], {}, {}, None, []
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
    with resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            o = json.loads(line[5:])
            if "error" in o:
                raise RuntimeError(str(o["error"])[:300])
            usage = o.get("usage") or usage
            for ch in o.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                c, r, tc = d.get("content"), d.get("reasoning") or d.get("reasoning_content"), d.get("tool_calls") or []
                for t in tc:
                    s = calls.setdefault(t.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    s["id"] = t.get("id") or s["id"]
                    fn = t.get("function") or {}
                    s["name"] += fn.get("name") or ""
                    s["arguments"] += fn.get("arguments") or ""
                if c or r or tc:
                    stamps.append(time.perf_counter())
                    text.append(c or "")
                    think.append(r or "")
            if time.perf_counter() - t0 > timeout:
                finish = "client_deadline"
                break
    t1 = time.perf_counter()
    ct = usage.get("completion_tokens", 0)
    dec = stamps[-1] - stamps[0] if len(stamps) > 1 else 0.0
    return {"content": "".join(text), "reasoning": "".join(think), "calls": [calls[k] for k in sorted(calls)], "finish": finish,
            "ttft": round(stamps[0] - t0, 3) if stamps else None, "wall": round(t1 - t0, 3), "pt": usage.get("prompt_tokens"), "ct": ct,
            "rt": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "tps": round((ct - 1) / dec, 2) if dec > 0 and ct > 1 else None, "stamps": stamps}


def metrics():
    out = {}
    try:
        for line in urllib.request.urlopen(A.base + "/metrics", timeout=20).read().decode().splitlines():
            if line.startswith("vllm:"):
                name = line.split("{")[0].split(" ")[0]
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    except OSError:
        pass
    return out


def idle(timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        m = metrics()
        if not m.get("vllm:num_requests_running") and not m.get("vllm:num_requests_waiting"):
            return
        time.sleep(1)
    raise RuntimeError("server never idle")


def slim(r, keep_text=200):
    r = {k: v for k, v in r.items() if k != "stamps"}
    r["reasoning_chars"] = len(r.pop("reasoning", ""))
    if keep_text is not None:
        r["content"] = r["content"][:keep_text]
    return r


class Sink:
    def __init__(self, name):
        self.f = open(os.path.join(A.out, name + ".jsonl"), "a")
        self.done = set()
        with open(os.path.join(A.out, name + ".jsonl")) as f:
            for line in f:
                o = json.loads(line)
                if not o.get("error"):
                    self.done.add((o["id"], o.get("rep", 0)))
        self.fail = 0

    def put(self, rec):
        with LOCK:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()
            self.fail = self.fail + 1 if rec.get("error") else 0
            if self.fail >= 8:
                log("8 consecutive errors, aborting")
                os._exit(3)


# ---------------------------------------------------------------- speed
SINGLE = {
    "code": ["Write a Python asyncio job queue with retries, backoff and priorities, with type hints and three unit tests.",
             "Implement an LRU plus TTL cache in Go with locking and table-driven tests."],
    "json": ["Return a JSON document describing a 6-node Kubernetes cluster with deployments, services, resource limits and probes.",
             "Produce a JSON catalog of 25 fictional hardware parts with id, name, dimensions, material, price tiers and tags."],
    "math": ["Prove that the sum of the first n odd positive integers equals n squared, then verify it for n from 1 to 15.",
             "Solve with working: the quadratic equations x^2 - (2k+1)x + k(k+1) = 0 for k = 1 to 12."],
    "prose": ["Explain in depth how RoCE v2 with priority flow control works across a switched fabric, including failure modes.",
              "Write a story of about 700 words about a lighthouse keeper who catalogs passing ships."],
}


def doc_prompt(tokens, salt, q):
    return f"Session {salt}. Reference log follows.\n" + agents._doc(int(tokens / agents.CAL), salt, []) + "\n" + q


def user(p):
    return [{"role": "user", "content": p}]


def speed():
    out = Sink("speed")

    def one(i, fn):
        if (i, 0) in out.done:
            return
        idle()
        log("speed", i)
        m0 = metrics()
        try:
            data = fn()
        except Exception as e:
            out.put({"id": i, "error": repr(e)[:400]})
            return
        idle()
        m1 = metrics()
        out.put({"id": i, "data": data,
                 "server_prefix_hits": m1.get("vllm:prefix_cache_hits_total", 0) - m0.get("vllm:prefix_cache_hits_total", 0),
                 "server_finished": m1.get("vllm:request_success_total", 0) - m0.get("vllm:request_success_total", 0)})

    for cat, ps in SINGLE.items():
        for k, p in enumerate(ps):
            one(f"single_{cat}_{k}", lambda: slim(stream(user(p), 8192, seed=7)))
    for size in (18000, 137000):
        for k in range(3):
            salt = f"h2h-pf-{size}-{k}"
            one(f"cold_{size // 1000}k_{k}", lambda: slim(stream(user(doc_prompt(size, salt, "Reply with OK.")), 16)))
            one(f"warm_{size // 1000}k_{k}", lambda: slim(stream(user(doc_prompt(size, salt, "Reply with OK.")), 16)))

    bases = [p for v in SINGLE.values() for p in v]

    def conc(n, t):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(n) as ex:
            rs = list(ex.map(lambda i: stream(user(f"{bases[i % len(bases)]} (variant {i}, round {t})"), 1024, seed=100 + i), range(n)))
        wall = time.perf_counter() - t0
        return {"wall": round(wall, 2), "out_tokens": sum(r["ct"] for r in rs), "total_tps": round(sum(r["ct"] for r in rs) / wall, 2),
                "max_ttft": max(r["ttft"] or 0 for r in rs), "min_stream_tps": min(r["tps"] or 0 for r in rs)}

    for n in (4, 8, 16):
        for t in range(2):
            one(f"conc{n}_{t}", lambda: conc(n, t))

    def stall():
        ps = ["Explain the history of the transistor in great detail.", "Write a very long story about a lighthouse keeper.",
              "Describe how TCP congestion control works, step by step, at length.", "Explain photosynthesis at great length."]
        with cf.ThreadPoolExecutor(5) as ex:
            fs = [ex.submit(stream, user(p), 6000) for p in ps]
            time.sleep(6)
            t0 = time.perf_counter()
            big = ex.submit(stream, user(doc_prompt(137000, "h2h-stall", "Reply with OK.")), 16).result()
            t1 = t0 + (big["ttft"] or big["wall"])
            rs = [f.result() for f in fs]
        gaps, covered = [], []
        for r in rs:
            st = r["stamps"]
            gaps.append(round(max([b - a for a, b in zip(st, st[1:]) if b >= t0 and a <= t1] or [0.0]), 3))
            covered.append(bool(st) and st[-1] >= t1)
        return {"big_pt": big["pt"], "big_ttft": big["ttft"], "worst_gap_s": max(gaps), "gaps": gaps, "streams_covered": covered}

    one("stall137k", stall)


# ---------------------------------------------------------------- quality
def quality():
    out = Sink("quality")
    tool = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a location.", "parameters": {
        "type": "object", "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["location"]}}}]
    todo = [(t, rep) for rep in range(A.reps) for t in tasks.QUALITY if (t["id"], rep) not in out.done and (not A.only or t["id"] in A.only)]

    def one(x):
        t, rep = x
        try:
            r = stream(user(t["prompt"]), 16384, tools=tool if t["kind"] == "tool" else None, seed=1000 + rep)
            out.put(dict(slim(r, None), id=t["id"], rep=rep))
            log("quality", t["id"], rep, r["finish"], r["ct"], r["wall"])
        except Exception as e:
            out.put({"id": t["id"], "rep": rep, "error": repr(e)[:400]})
            log("quality ERROR", t["id"], rep, repr(e)[:200])

    with cf.ThreadPoolExecutor(A.parallel) as ex:
        list(ex.map(one, todo))


# ---------------------------------------------------------------- agents
def run_agent(t, rep):
    world = agents.base_world()
    world["files"].update(t["files"])
    world["docs"] = list(t["docs"])
    msgs = [{"role": "system", "content": t["system"]}]
    calls, finals, steps = [], [], []
    t0 = time.perf_counter()
    for turn, text in enumerate(t["turns"]):
        msgs.append({"role": "user", "content": text})
        final = ""
        for step in range(8):
            r = stream(msgs, 16384, tools=t["tools"] or None, seed=2000 + rep * 100 + step)
            steps.append({k: r[k] for k in ("ttft", "wall", "pt", "ct", "rt", "cached", "finish")})
            m = {"role": "assistant", "content": r["content"]}
            if r["reasoning"]:
                m["reasoning_content"] = m["reasoning"] = r["reasoning"]
            if r["calls"]:
                for k, c in enumerate(r["calls"]):
                    c["id"] = c["id"] or f"call{turn}{step}{k:03d}"
                m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in r["calls"]]
            msgs.append(m)
            final = r["content"]
            if not r["calls"]:
                break
            for c in r["calls"]:
                try:
                    a = json.loads(c["arguments"] or "{}")
                    assert isinstance(a, dict)
                    res = agents.run_tool(world, c["name"], a, t["flags"])
                except (ValueError, AssertionError, TypeError, AttributeError, KeyError) as e:
                    a, res = {"_bad": c["arguments"]}, {"error": f"invalid arguments: {type(e).__name__}"}
                calls.append((turn, step, c["name"], a))
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": json.dumps(res)})
        finals.append(final)
    return {"id": t["id"], "rep": rep, "cat": t["cat"], "calls": calls, "final": finals[-1], "finals": finals, "world": {"files": world["files"]},
            "steps": steps, "wall": round(time.perf_counter() - t0, 2), "last_reasoning": (msgs[-1].get("reasoning_content") or "")[-600:]}


def agent_section():
    out = Sink("agents")
    todo = [(t, rep) for rep in range(A.reps) for t in agents.TASKS if (t["id"], rep) not in out.done and (not A.only or t["id"] in A.only)]

    def one(x):
        t, rep = x
        try:
            rec = run_agent(t, rep)
            out.put(rec)
            log("agent", t["id"], rep, "calls", len(rec["calls"]), rec["wall"])
        except Exception as e:
            out.put({"id": t["id"], "rep": rep, "error": repr(e)[:400]})
            log("agent ERROR", t["id"], rep, repr(e)[:200])

    with cf.ThreadPoolExecutor(max(1, A.parallel // 2)) as ex:
        list(ex.map(one, [x for x in todo if x[0]["cat"] != "recall"]))
    for x in [x for x in todo if x[0]["cat"] == "recall"]:  # long prompts one at a time: bounded KV pressure
        one(x)


# ---------------------------------------------------------------- vision (NemoChonk only)
def png(w, h, boxes):
    px = [bytearray(b"\xff\xff\xff" * w) for _ in range(h)]
    for x0, y0, x1, y1, rgb in boxes:
        for y in range(y0, y1):
            px[y][3 * x0:3 * x1] = bytes(rgb) * (x1 - x0)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(r) for r in px)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def vision():
    out = Sink("vision")
    red, blue = (220, 20, 20), (20, 40, 210)
    boxes = [(20, 30, 90, 100, red), (110, 30, 180, 100, blue), (200, 30, 270, 100, red), (290, 30, 360, 100, red), (110, 160, 180, 230, blue)]
    url = "data:image/png;base64," + base64.b64encode(png(384, 256, boxes)).decode()
    for rep in range(3):
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "How many red squares and how many blue squares are there? Reply exactly as: red=N blue=M"}]}]
        try:
            r = stream(msg, 4096, seed=rep)
            out.put(dict(slim(r, None), id="vision_squares", rep=rep, ok="red=3 blue=2" in r["content"]))
        except Exception as e:
            out.put({"id": "vision_squares", "rep": rep, "error": repr(e)[:400]})


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=PROFILES)
    ap.add_argument("--model", default="")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="speed,quality,agents")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--only", default="")
    A = ap.parse_args()
    A.only = set(filter(None, A.only.split(",")))
    if A.model:
        PROFILES[A.profile]["model"] = A.model
    os.makedirs(A.out, exist_ok=True)
    fns = {"speed": speed, "quality": quality, "agents": agent_section, "vision": vision}
    for s in A.sections.split(","):
        log("section", s, "start")
        fns[s]()
        log("section", s, "done")


if __name__ == "__main__":
    main()
