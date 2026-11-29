"""Paired draft-staging comparison over results/<arm>/dab-<tag>.json (run_exp.sh DRAFTAB=1 phase).

Per pair (tag): the two c2 streams' slower/median decode tok/s and the aggregate, per arm, and whether the greedy
reply text (sha) is the same in every arm. Tags 1..N are fresh short-doc pairs; o1..oM repeat the wave-6 shortctx
pair (seed ernie55-short-v1). A stream below --collapse tok/s counts as collapsed draft acceptance (~24 tok/s vs
~36-42 normal on this harness).
Usage (on spark3): python3 -I dab_compare.py <arm> <arm> ... [--collapse 30] [--root DIR]
"""
import glob
import json
import re
import statistics as st
import sys

argv = sys.argv[1:]
opts = {}
for k in ("--collapse", "--root"):
    if k in argv:
        i = argv.index(k)
        opts[k] = argv[i + 1]
        del argv[i:i + 2]
cut = float(opts.get("--collapse", 30))
root = opts.get("--root", "/var/tmp/ernie55/hillclimb/tf/results")
arms = {}
for arm in argv:
    rows = {}
    for f in glob.glob(f"{root}/{arm}/dab-*.json"):
        m = re.search(r"dab-(\d+|o\d+)\.json$", f)
        if not m:  # not a pair file of this phase
            continue
        tag = m.group(1)
        d = json.load(open(f))
        lv = [r for r in d["levels"] if r["concurrency"] == 2]
        if lv:
            r = lv[0]
            rows[tag] = {"min": r["per_stream_decode_min"], "med": r["per_stream_decode_median"],
                         "agg": r["aggregate_tok_s"], "sha": r.get("sha"),
                         "needle": sum(x["ok"] for x in d.get("needle", [])), "of": len(d.get("needle", []))}
    arms[arm] = rows


def order(t):
    return (1, int(t[1:])) if t.startswith("o") else (0, int(t))


tags = sorted(set().union(*[set(r) for r in arms.values()]), key=order) if arms else []
print("pair " + "".join(f"{a:>36s}" for a in argv) + "  same text")
for t in tags:
    cells, shas = [], set()
    for a in argv:
        r = arms[a].get(t)
        if r:
            shas.add(json.dumps(r["sha"]))
            cells.append(f"{r['min']:5.1f}/{r['med']:5.1f} agg {r['agg']:5.1f} n{r['needle']}/{r['of']}")
        else:
            cells.append("-")
    same = "yes" if len(shas) == 1 else ("n/a" if not shas else "NO")
    print(f"{t:>4s} " + "".join(f"{c:>36s}" for c in cells) + f"  {same}")
for a in argv:
    for label, keep in (("fresh", lambda t: not t.startswith("o")), ("wave-6 pair", lambda t: t.startswith("o"))):
        v = [r for t, r in arms[a].items() if keep(t)]
        if not v:
            continue
        coll = sum(1 for r in v if r["min"] < cut)
        print(f"{a} [{label}]: pairs {len(v)}, with a collapsed stream (<{cut:g} tok/s) {coll}, median slower stream "
              f"{st.median(r['min'] for r in v):.1f}, median aggregate {st.median(r['agg'] for r in v):.1f}, "
              f"needles {sum(r['needle'] for r in v)}/{sum(r['of'] for r in v)}")
