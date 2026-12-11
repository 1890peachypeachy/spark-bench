#!/usr/bin/env python3
"""Summarise a gr8 g6s2shim log for Hermes fit: max_tokens caps, length stops, concurrency, per-stream rate.

Usage: scp spark3:/var/tmp/gr8/home/out/shim.log . && python3 analyze_shim.py shim.log [since]
"""
import collections
import datetime as dt
import re
import sys

ADM = re.compile(r"^(\S+ \S+) INFO g6s2shim: req\.(\d+) \S+: (\d+) prompt, n_gen (\d+) admitted to the queue \((\d+) in flight\)")
END = re.compile(r"^(\S+ \S+) INFO g6s2shim: req\.(\d+) end (\w+)(?: (\d+) tokens)?")
RDY = re.compile(r"^(\S+ \S+) INFO g6s2shim: engine ready")
SHARE_LIMIT = 49152


def ts(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f")


def main(path, since="2026-12-06"):
    boot, reqs = -1, {}
    for line in open(path):
        if RDY.match(line):
            boot += 1
            continue
        m = ADM.match(line)
        if m and m.group(1) >= since:
            reqs[(boot, m.group(2))] = dict(t0=ts(m.group(1)), prompt=int(m.group(3)), ngen=int(m.group(4)), infl=int(m.group(5)))
            continue
        m = END.match(line)
        if m and (boot, m.group(2)) in reqs:
            reqs[(boot, m.group(2))].update(t1=ts(m.group(1)), reason=m.group(3), tok=int(m.group(4) or 0))
    done = [r for r in reqs.values() if "reason" in r]
    print("requests", len(reqs), "ended", len(done))
    print("n_gen top", collections.Counter(r["ngen"] for r in reqs.values()).most_common(6))
    print("ends", collections.Counter(r["reason"] for r in done))
    print("length by n_gen", collections.Counter(r["ngen"] for r in done if r["reason"] == "length").most_common(8))
    print("share-eligible", sum(r["prompt"] + r["ngen"] <= SHARE_LIMIT for r in reqs.values()))
    for lo, hi in [(0, 49152), (49152, 131072), (131072, 10**8)]:
        for name, (a, b) in (("solo", (1, 1)), ("conc", (2, 99))):
            xs = sorted(
                r["tok"] / (r["t1"] - r["t0"]).total_seconds()
                for r in done
                if r["reason"] == "stop" and r["tok"] >= 300 and lo <= r["prompt"] < hi and a <= r["infl"] <= b
                and (r["t1"] - r["t0"]).total_seconds() > 0
            )
            if xs:
                print(f"prompt {lo // 1024}K-{hi // 1024}K {name}: n={len(xs)} e2e tok/s p50={xs[len(xs) // 2]:.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
