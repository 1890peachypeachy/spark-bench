#!/usr/bin/env python3
"""Tabulate v13 arm results. Usage: compare.py <dir containing <arm>/result.json>"""
import glob, json, os, sys

D = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{D}/*/result.json")):
    r = json.load(open(f)); hc = r.get("hc") or {}; lc = r.get("lc") or {}
    c = hc.get("conc") or {}
    g = lambda k, s: (lc.get(k) or {}).get(s)
    rows.append([
        r["arm"], (r.get("kv") or "").replace("GPU KV cache size: ", "").replace(" tokens", ""),
        f"{hc.get('gate_math')}/{hc.get('gate_tool')}", hc.get("c1_mean"), hc.get("c1_mtp_accept"),
        hc.get("pf16k_cold_tps"), hc.get("pf16k_warm_ttft"),
        (c.get("c4") or {}).get("total_tps"), (c.get("c8") or {}).get("total_tps"), (c.get("c16") or {}).get("total_tps"),
        g("agent_edit", "tps"),
        g("ctx32k", "decode_tps"), g("ctx80k", "decode_tps"), g("ctx128k", "decode_tps"),
        g("ctx128k", "cold_pf_tps"),
        "".join("Y" if g(k, "needle_ok") else "n" for k in ("ctx32k", "ctx80k", "ctx128k")),
        g("stall", "worst_gap_s"),
    ])
hdr = ["arm", "KV tok", "gates", "c1", "acc", "pf16k", "warm16k", "c4", "c8", "c16", "edit", "dec32k", "dec80k", "dec128k", "pf128k", "needle", "stall_gap"]
print(" | ".join(hdr))
for r in rows:
    print(" | ".join("-" if v is None else str(v) for v in r))
