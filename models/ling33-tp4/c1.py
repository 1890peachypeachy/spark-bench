#!/usr/bin/env python3
"""Single-stream (c1) decode screen for an OpenAI-compatible lane.

Purpose: a small, honest before/after decode number you can run against the
incumbent lane and then the challenger, with the SAME prompts and the SAME code,
so a lane swap can be argued from measurement instead of the recipe's brochure.

Why this exists rather than a hand-rolled curl loop -- it encodes the three
mistakes that make reasoning-model decode numbers fiction:

  1. Thinking-ON lanes stream generated tokens under the "reasoning" delta key
     (vLLM) or "reasoning_content" (some builds), NOT "content", and return
     message.content = None. Watching only "content" yields either no rows at
     all, or a window that covers just the tail of the generation while the
     token count covers all of it -- inflating tok/s several-fold.
  2. Speculative decoding delivers MULTI-TOKEN bursts in one delta, so counting
     stream chunks undercounts tokens. Token counts come from usage.
  3. A "c1" number measured while ANY foreign request is in flight is really a
     c2 number. Batch-uniform spec decode drops the draft length for the whole
     batch as soon as a second request appears, so every stream slows -- worth
     1.6-1.8x on a live lane. Checking concurrency only before and after a
     sample misses traffic that joins AND leaves inside it, so this polls
     throughout each sample and DISCARDS contaminated ones.

So: the decode window starts at the first token of ANY kind, the count comes
from usage.completion_tokens via stream_options.include_usage, and every sample
is idle-gated on peak concurrency.

TTFT is excluded from the rate and reported separately -- a lane can win decode
and still lose the agent loop on TTFT, so never collapse them into one number.

Run it from a host that can reach the lane's Tailscale (100.x) endpoint; the CX7
fabric addresses (10.73.0.x) are Spark-node-only and are not routable from the Mac.

Usage:
  python3 c1_decode_screen.py --base http://127.0.0.1:8888 --model <served-name> \
      --max-tokens 1200 --repeat 3 --out baseline.json

Report the MEDIAN of the repeats per workload, and discard run 1 if the lane was
cold -- the first generation after boot absorbs one-time kernel/JIT work.

Expect code and structured to land WELL ABOVE prose: they emit ~zero reasoning
tokens while prose spends most of its budget thinking. If the three converge,
suspect contamination or a mis-placed window before believing the lane is slow.
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

# Three workload shapes, because decode rate is workload-dependent on these lanes:
# prose is the slowest/most token-hungry, structured output tends to run fastest.
PROMPTS = {
    "prose": (
        "Write three tight paragraphs explaining how wear leveling works in a "
        "consumer SSD, and why write amplification shortens drive life."
    ),
    "code": (
        "Write a Python function that parses an OpenAI-compatible SSE stream from "
        "a file object and yields (event_index, delta_text) tuples. Include "
        "docstring and error handling for malformed lines."
    ),
    "structured": (
        "Return a JSON object with keys 'nodes' (list of 4 objects, each with "
        "'id', 'role', 'ports' as a list of ints) and 'summary' (string). "
        "Describe a 4-node GPU serving cluster. Output JSON only."
    ),
}

# Generated-token delta keys, in the order we prefer to read them. All three are
# real generated tokens and any of them must start the decode window.
TOKEN_KEYS = ("content", "reasoning", "reasoning_content")

# Engine gauges for in-flight requests. vLLM and SGLang name theirs differently.
RUNNING_METRICS = ("vllm:num_requests_running", "sglang:num_running_reqs")


def requests_running(base):
    """In-flight requests on the lane, or -1 if /metrics is unreadable.

    -1 means "cannot gate" and is deliberately distinct from 0: a scrape failure
    must not be silently read as an idle lane.
    """
    try:
        with urllib.request.urlopen(
            f"{base.rstrip('/')}/metrics", timeout=5
        ) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return -1

    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        if not line.startswith(RUNNING_METRICS):
            continue
        try:
            total += float(line.rsplit(" ", 1)[1])
            found = True
        except (ValueError, IndexError):
            continue
    return int(total) if found else -1


class ConcurrencyWatch:
    """Poll /metrics for the life of a sample and remember PEAK concurrency.

    Before/after checks are not enough: a request that starts and finishes inside
    our sample window is invisible to them, yet it still drops the batch's draft
    length and costs us a large fraction of the measured rate.
    """

    def __init__(self, base, interval=0.25):
        self.base = base
        self.interval = interval
        self.peak = 0
        self.unreadable = False
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            n = requests_running(self.base)
            if n < 0:
                self.unreadable = True
            elif n > self.peak:
                self.peak = n
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return False


def wait_for_idle(base, timeout=300, poll=3):
    """Block until the lane reports zero in-flight requests.

    Returns True when idle, False on timeout, None when /metrics cannot be read
    (caller decides; we warn rather than pretend the lane was idle).
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        n = requests_running(base)
        if n < 0:
            return None
        if n == 0:
            return True
        time.sleep(poll)
    return False


def stream_once(base, model, prompt, max_tokens, temperature, timeout):
    """One streaming request. Returns dict with ttft_s, decode_s, tokens, rate."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        # Without this, a streamed response carries no usage block and we would be
        # forced to count chunks -- which spec-decode bursts make wrong.
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    first_tok = None
    last_tok = None
    usage = None
    seen_keys = set()
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue

            if obj.get("usage"):
                usage = obj["usage"]

            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = ""
                for key in TOKEN_KEYS:
                    val = delta.get(key)
                    if val:
                        piece = val
                        seen_keys.add(key)
                        break
                if piece:
                    now = time.perf_counter()
                    if first_tok is None:
                        first_tok = now
                    last_tok = now
                    chunks += 1

    if first_tok is None:
        raise RuntimeError(
            "no generated-token deltas seen -- inspect the raw delta keys for this "
            "build before trusting any rate from it"
        )

    tokens = (usage or {}).get("completion_tokens")
    if not tokens:
        raise RuntimeError(
            "no usage.completion_tokens in stream; refusing to derive a rate from "
            "chunk count (spec-decode bursts make chunks != tokens)"
        )

    ttft = first_tok - t0
    decode_s = max(last_tok - first_tok, 1e-9)
    # tokens-1: the first token's arrival is the window start, not a decode interval.
    rate = (tokens - 1) / decode_s if tokens > 1 else 0.0
    return {
        "ttft_s": round(ttft, 3),
        "decode_s": round(decode_s, 3),
        "tokens": tokens,
        "decode_tok_s": round(rate, 1),
        "chunks": chunks,
        "delta_keys": sorted(seen_keys),
        "reasoning_tokens": (usage or {}).get(
            "completion_tokens_details", {}
        ).get("reasoning_tokens"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="e.g. http://127.0.0.1:8888")
    ap.add_argument("--model", required=True, help="served model name from /v1/models")
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--workloads", default="prose,code,structured")
    ap.add_argument(
        "--max-attempts",
        type=int,
        default=6,
        help="attempts per wanted sample before giving up on a clean c1",
    )
    ap.add_argument(
        "--allow-busy",
        action="store_true",
        help="do not idle-gate; results are NOT c1 and are labelled contaminated",
    )
    ap.add_argument("--out", help="write full JSON results here")
    a = ap.parse_args()

    wanted = [w.strip() for w in a.workloads.split(",") if w.strip()]
    results = {}
    discarded_total = 0
    warned_unreadable = False

    for name in wanted:
        prompt = PROMPTS.get(name)
        if prompt is None:
            print(f"unknown workload {name!r}, skipping", file=sys.stderr)
            continue

        reps = []
        attempts = 0
        budget = a.repeat * max(a.max_attempts, 1)
        while len(reps) < a.repeat and attempts < budget:
            attempts += 1

            if not a.allow_busy:
                idle = wait_for_idle(a.base)
                if idle is None and not warned_unreadable:
                    warned_unreadable = True
                    print(
                        "WARNING: /metrics unreadable -- cannot idle-gate; "
                        "treat these numbers as unverified",
                        file=sys.stderr,
                    )
                elif idle is False:
                    print(
                        f"[{name}] lane never went idle; skipping this sample",
                        file=sys.stderr,
                    )
                    continue

            try:
                if a.allow_busy:
                    r = stream_once(
                        a.base, a.model, prompt, a.max_tokens, a.temperature, a.timeout
                    )
                    r["peak_concurrency"] = None
                else:
                    with ConcurrencyWatch(a.base) as watch:
                        r = stream_once(
                            a.base,
                            a.model,
                            prompt,
                            a.max_tokens,
                            a.temperature,
                            a.timeout,
                        )
                    r["peak_concurrency"] = watch.peak
                    # Our own request counts as 1; anything above that is foreign
                    # traffic that slowed the whole batch.
                    if watch.peak > 1:
                        discarded_total += 1
                        print(
                            f"[{name} try{attempts}] DISCARDED "
                            f"{r['decode_tok_s']} tok/s -- peak concurrency "
                            f"{watch.peak}, not a c1 sample",
                            file=sys.stderr,
                        )
                        continue
            except Exception as exc:  # report, never silently drop a row
                print(f"[{name} try{attempts}] FAILED: {exc}", file=sys.stderr)
                continue

            reps.append(r)
            print(
                f"[{name} rep{len(reps)}] {r['decode_tok_s']} tok/s "
                f"ttft={r['ttft_s']}s tokens={r['tokens']} "
                f"keys={r['delta_keys']} reasoning={r['reasoning_tokens']}"
            )

        if len(reps) < a.repeat:
            print(
                f"[{name}] only {len(reps)}/{a.repeat} clean samples after "
                f"{attempts} attempts -- lane is too busy for a c1 number",
                file=sys.stderr,
            )

        if reps:
            rates = [r["decode_tok_s"] for r in reps]
            results[name] = {
                "reps": reps,
                "clean_samples": len(reps),
                "median_decode_tok_s": round(statistics.median(rates), 1),
                "median_ttft_s": round(
                    statistics.median([r["ttft_s"] for r in reps]), 3
                ),
            }

    label = "CONTAMINATED (--allow-busy)" if a.allow_busy else "idle-gated c1"
    print(f"\n=== summary ({label}; median of reps) ===")
    for name, v in results.items():
        print(
            f"{name:11s} {v['median_decode_tok_s']:7.1f} tok/s   "
            f"ttft {v['median_ttft_s']}s   n={v['clean_samples']}"
        )
    if discarded_total:
        print(f"discarded {discarded_total} contaminated sample(s)")
    if results and not a.allow_busy:
        print(
            "sanity: code and structured should sit WELL ABOVE prose; if they "
            "converge, suspect the harness before the hardware"
        )

    if a.out:
        payload = {
            "base": a.base,
            "model": a.model,
            "max_tokens": a.max_tokens,
            "temperature": a.temperature,
            "repeat": a.repeat,
            "idle_gated": not a.allow_busy,
            "discarded_contaminated": discarded_total,
            "results": results,
        }
        with open(a.out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nwrote {a.out}")

    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
