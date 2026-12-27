#!/usr/bin/env python3
"""Repeat-lookup probe for the campaign28 ledger miss. Stdlib only, synthetic prompts, ~3 minutes.

Run on the Ling head, only when the lane is idle and nobody else owns it:
    python3 probe.py http://127.0.0.1:8899 out.json

"end": the exact c28_b7168 document (bar the time salt). At batch 5376 its 26880 cache
       boundary is also a chunk end.
"mid": the same document plus 130 filler events, so the cache boundary (28672) falls inside
       a 5376 chunk and takes the internal-checkpoint path that only b7168 took in the ledger.
Stops as soon as it sees a request it did not send.
"""
import json
import random
import sys
import time
import urllib.request

WHO = ["Ada", "Bruno", "Cleo", "Dmitri", "Elif", "Farid", "Greta", "Hugo", "Ines", "Jonas"]
NAMES = {3: "Kestrel", 5: "Juniper", 7: "Mallow"}
MODEL = "Ling-3.3-flash"
WARM, FRESH, LIMIT_S, BLOCK, BATCH = 40, 3, 300, 1792, 5376


def body_text(extra):
    # Same RNG call order as ledger() in bench28.py.
    r = random.Random("c28_b7168-ledger")
    lines = [f"Event {i}: locker {r.randint(10, 60)} is reassigned to {r.choice(WHO)}." for i in range(1600)]
    for locker, name in NAMES.items():
        lines.insert(r.randint(100, 500), f"Event A{locker}: locker {locker} is reassigned to Obsolete{locker}.")
        lines.insert(r.randint(900, 1500), f"Event B{locker}: locker {locker} is reassigned to {name}.")
    f = random.Random("filler")
    lines += [f"Event {1600 + i}: locker {f.randint(10, 60)} is reassigned to {f.choice(WHO)}." for i in range(extra)]
    return " ".join(lines)


class Lane:
    def __init__(self, base):
        self.base, self.done, self.t0 = base, None, time.time()

    def counts(self):
        out = {"run": 0.0, "done": 0.0, "hits": 0.0}
        keys = {"vllm:num_requests_running{": "run", "vllm:num_requests_waiting{": "run",
                "vllm:request_success_total{": "done", "vllm:prefix_cache_hits_total{": "hits"}
        for line in urllib.request.urlopen(self.base + "/metrics", timeout=20).read().decode().splitlines():
            for prefix, k in keys.items():
                if line.startswith(prefix):
                    out[k] += float(line.rsplit(" ", 1)[1])
        return out

    def guard(self):
        """Lane must be empty and the finished count must be exactly what we caused."""
        for _ in range(20):
            c = self.counts()
            if self.done is None or c["done"] >= self.done:
                break
            time.sleep(0.1)
        if c["run"] or (self.done is not None and c["done"] != self.done):
            raise SystemExit(f"STOP: foreign traffic (running={c['run']}, finished={c['done']}, expected={self.done})")
        if time.time() - self.t0 > LIMIT_S:
            raise SystemExit("STOP: time limit")
        self.done = c["done"]
        return c

    def ask(self, doc, locker):
        before = self.guard()
        body = {"model": MODEL, "temperature": 0, "max_tokens": 24, "logprobs": True, "top_logprobs": 10,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": doc},
                             {"role": "user", "content": f"Who holds locker {locker} after all events? Reply with the value only."}]}
        req = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(req, timeout=120))
        self.done += 1
        time.sleep(0.3)
        after = self.guard()
        ch = res["choices"][0]
        toks = ch["logprobs"]["content"]
        # First token that carries text: that is where the name is chosen.
        first = next((t for t in toks if t["token"].strip()), toks[0])
        top = first["top_logprobs"]
        return {"locker": locker, "ans": ch["message"]["content"].strip(), "ok": NAMES[locker] in ch["message"]["content"],
                "pt": res["usage"]["prompt_tokens"], "hits": after["hits"] - before["hits"],
                "margin": top[0]["logprob"] - top[1]["logprob"], "first": first["token"], "lp": first["logprob"],
                "top": [(t["token"], t["logprob"]) for t in top]}


def main():
    base, out = sys.argv[1], sys.argv[2]
    lane = Lane(base)
    start = lane.guard()["done"]
    time.sleep(15)
    if lane.counts()["done"] != start:
        raise SystemExit("STOP: lane in use")
    res = {}

    def save():
        json.dump(res, open(out, "w"), indent=1)

    for tag, extra in (("end", 0), ("mid", 130)):
        text = body_text(extra)
        doc = f"Session {time.time_ns()}. Events are in time order.\n{text}"
        rows = res[tag] = {"cold": [lane.ask(doc, 7)], "warm": [], "other": [], "fresh": []}
        hit = (rows["cold"][0]["pt"] - 1) // BLOCK * BLOCK
        rows["boundary"] = {"cached": hit, "inside_chunk": hit % BATCH != 0}
        for i in range(WARM):
            if i % 5 == 4:  # other questions in between, so block placement moves
                rows["other"].append(lane.ask(doc, 3))
                rows["other"].append(lane.ask(doc, 5))
            rows["warm"].append(lane.ask(doc, 7))
            save()
        for _ in range(FRESH):
            rows["fresh"].append(lane.ask(f"Session {time.time_ns()}. Events are in time order.\n{text}", 7))
            save()
        warm = rows["warm"]
        print(tag, rows["boundary"], "pt", warm[0]["pt"],
              "| warm wrong", sum(not r["ok"] for r in warm), "/", len(warm),
              "| distinct warm logprob vectors", len({json.dumps(r["top"]) for r in warm}),
              "| warm margin min/max %.3f %.3f" % (min(r["margin"] for r in warm), max(r["margin"] for r in warm)),
              "| fresh wrong", sum(not r["ok"] for r in rows["fresh"]), "/", FRESH,
              "| fresh margins", [round(r["margin"], 3) for r in rows["fresh"]], flush=True)


if __name__ == "__main__":
    main()
