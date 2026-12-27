#!/usr/bin/env python3
"""Summarize campaign28 run directory into one sanitized JSON. Usage: summarize28.py <run_dir> [out.json]"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ARMS = ["c28_a", "c28_b7168", "c28_csa128", "c28_prob", "c28_a2"]
med = st.median


def decode(rows):
    out = {"mean_tps": round(st.mean(r["tps"] for r in rows), 2)}
    cats = {}
    for c in ("code", "json", "math", "prose"):
        rs = [r for r in rows if r["cat"] == c]
        drafts = sum(r["drafts"] for r in rs)
        cats[c] = {"tps": round(st.mean(r["tps"] for r in rs), 2),
                   "accept_len": round(1 + sum(r["accepted"] for r in rs) / drafts, 3) if drafts else None,
                   "pos_accept": [round(sum(r["accepted_pos"][k] for r in rs) / drafts, 3) for k in range(5)] if drafts else None,
                   "rounds_per_s": round(drafts / sum(r["dec_s"] for r in rs), 2)}
    out["categories"] = cats
    return out


def clocks(path):
    rows = {}
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 7 or not p[0].isdigit():
            continue
        rows.setdefault(p[1], []).append((float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6])))
    out = {}
    for rank, v in sorted(rows.items()):
        busy = [x for x in v if x[2] >= 90]
        out[rank] = {"sm_mhz_busy_median": med(x[0] for x in busy) if busy else None, "temp_c_max": max(x[1] for x in v),
                     "mem_avail_gib_min": round(min(x[3] for x in v) / 1048576, 1), "gpu_gib_max": round(max(x[4] for x in v) / 1024, 1)}
    return out


def arm(d):
    b = json.loads((d / "bench.json").read_text())
    s = b["sections"]
    data = {k: v["data"] for k, v in s.items()}
    out = {"complete": b.get("complete", False),
           "errors": {k: v["data"]["error"] for k, v in s.items() if isinstance(v["data"], dict) and "error" in v["data"]},
           "unclean_sections": [k for k, v in s.items() if not v["meta"]["clean"]],
           "preemptions": sum(v["meta"]["preemptions"] for v in s.values())}
    q = json.loads((d / "quality.json").read_text())
    out["qc"] = {"passed": q["passed"], "total": q["total"], "failed": [t["id"] for t in q["results"] if not t["passed"]]}
    boot = d / "engine-rank0.log"
    if boot.exists():
        t = boot.read_text(errors="replace")
        kv = re.findall(r"GPU KV cache size: ([\d,]+)", t)
        out["kv_tokens"] = int(kv[-1].replace(",", "")) if kv else None
        out["kv_block_sizes"] = re.findall(r"kv cache group sizes (\([^)]*\))|kv lcm block sizes (\d+)", t)[:1]
    for name in ("c1_t0", "c1_t07"):
        if isinstance(data.get(name), list):
            out[name] = decode(data[name])
    for name in ("pf18k", "pf137k"):
        v = data.get(name)
        if isinstance(v, list):
            chunks = [c for r in v for c in r["chunks"]]
            out[name] = {"tps_median": med(r["tps"] for r in v), "tps": [r["tps"] for r in v], "pt": v[0]["pt"],
                         "max_chunk": max(chunks or [0]), "chunks_first_trial": v[0]["chunks"][:6], "cold_hits": sum(r["hits"] for r in v)}
    for name in ("c8", "c16"):
        v = data.get(name)
        if isinstance(v, list):
            out[name] = {"total_tps_median": med(r["total_tps"] for r in v), "total_tps": [r["total_tps"] for r in v],
                         "max_ttft": max(r["max_ttft"] for r in v), "min_stream_tps": min(r["min_stream_tps"] for r in v)}
    for name in ("needle137k", "needle200k", "needle261k", "ledger", "appendonly", "diverge", "eviction", "tools", "stall30k", "stall137k"):
        out[name] = data.get(name)
    if (d / "clocks.txt").exists():
        out["ranks"] = clocks(d / "clocks.txt")
    return out


def main():
    run = Path(sys.argv[1])
    res = {"campaign": "ling33-tp4 campaign28", "date": "2026-12-27", "arms": {}}
    for a in ARMS:
        if (run / a / "bench.json").exists():
            res["arms"][a] = arm(run / a)
        elif (run / a).exists():
            res["arms"][a] = {"failed": True}
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n")
    for a, v in res["arms"].items():
        if v.get("failed"):
            print(a, "FAILED")
            continue
        line = [a, "qc", f"{v['qc']['passed']}/16", "kv", v.get("kv_tokens")]
        for k, f in (("c1_t0", "mean_tps"), ("c1_t07", "mean_tps"), ("pf18k", "tps_median"), ("pf137k", "tps_median"),
                     ("pf137k", "max_chunk"), ("c8", "total_tps_median"), ("c16", "total_tps_median")):
            line += [f"{k}.{f}", v.get(k, {}).get(f)]
        line += ["gap30k", (v.get("stall30k") or {}).get("worst_gap_s"), "gap137k", (v.get("stall137k") or {}).get("worst_gap_s")]
        oks = {k: (v.get(k) or {}).get("ok") for k in ("needle137k", "needle200k", "needle261k", "ledger", "appendonly", "diverge", "eviction", "tools")}
        line += ["FAILED_GATES", [k for k, ok in oks.items() if ok is not True], "errors", list(v["errors"]), "unclean", v["unclean_sections"]]
        print(*line)


if __name__ == "__main__":
    main()
