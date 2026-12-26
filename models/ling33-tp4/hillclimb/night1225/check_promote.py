import json, pathlib, sys
best = None
for arm in sys.argv[1:]:
    d = pathlib.Path(arm)
    hc_p, lc_p = d / "hc.log", d / "lc.log"
    if not (hc_p.exists() and lc_p.exists()):
        continue
    hc_t = hc_p.read_text()
    lc_t = lc_p.read_text()
    if "math=True" not in hc_t or "tool=True" not in hc_t or "JSON_RESULT:" not in hc_t or "JSON_RESULT:" not in lc_t:
        continue
    hc = json.loads(hc_t.split("JSON_RESULT:")[-1])
    lc = json.loads(lc_t.split("JSON_RESULT:")[-1])
    if not (lc.get("agent_edit", {}).get("correct_prefix") and all(lc.get(t, {}).get("needle_ok") for t in ("ctx32k", "ctx80k", "ctx128k"))):
        continue
    c1 = float(hc.get("c1_mean", 0))
    acc = float(hc.get("c1_mtp_accept", 0))
    if c1 >= 42.0 and acc > 1.5:
        cand = (c1, acc, d.name, hc.get("pf16k_cold_tps", 0))
        if best is None or cand[0] > best[0]:
            best = cand
if best:
    print(f"PROMOTE {best[2]} c1={best[0]:.2f} acc={best[1]:.2f} pf16k={best[3]}")
    sys.exit(0)
sys.exit(1)
