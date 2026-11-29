#!/usr/bin/env python3
"""Compare quality results across configs. Reads results/q_<name>.json + speed_<name>.txt."""
import json, os, sys
R = os.path.expanduser("~/.hermes/profiles/spark/cache/scratch/results")
names = [n for n in ("native", "pico_max", "pico_lossless") if os.path.exists(f"{R}/q_{n}.json")]
D = {n: json.load(open(f"{R}/q_{n}.json")) for n in names}

def prefix_len(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    return i

print("== Correctness (auto-scored)")
print(f"{'config':<15} {'qa':>6} {'code':>6}   missed")
for n in names:
    qa = D[n]["qa"]; co = D[n]["code"]
    miss = [k for k, v in {**qa, **co}.items() if not v["ok"]]
    print(f"{n:<15} {sum(v['ok'] for v in qa.values()):>3}/{len(qa):<2} {sum(v['ok'] for v in co.values()):>3}/{len(co):<2}   {', '.join(miss) or '-'}")

print("\n== Open-ended output vs native (temperature 0; 'same' = identical text)")
if "native" in D:
    for n in names:
        if n == "native": continue
        same = 0; rows = []
        for i, v in D[n]["open"].items():
            a, b = D["native"]["open"][i]["text"], v["text"]
            p = prefix_len(a, b); same += (a == b)
            rows.append(f"{p}/{min(len(a), len(b))}")
        print(f"{n:<15} identical {same}/{len(D[n]['open'])}   common-prefix chars per prompt: {' '.join(rows)}")
if "pico_max" in D and "pico_lossless" in D:
    same = 0; rows = []
    for i, v in D["pico_max"]["open"].items():
        a, b = D["pico_lossless"]["open"][i]["text"], v["text"]
        p = prefix_len(a, b); same += (a == b); rows.append(f"{p}/{min(len(a), len(b))}")
    print(f"{'max vs lossless':<15} identical {same}/{len(D['pico_max']['open'])}   common-prefix chars per prompt: {' '.join(rows)}")

print("\n== Speed (bench.py: temp 0, 400 tokens; per-stream tok/s | aggregate tok/s)")
for n in names:
    f = f"{R}/speed_{n}.txt"
    if os.path.exists(f):
        print(f"-- {n}"); print(open(f).read().rstrip())
print("\n== Single-stream tok/s over the whole quality run")
for n in names:
    print(f"{n:<15} {D[n]['toks']/D[n]['secs']:.1f}")
