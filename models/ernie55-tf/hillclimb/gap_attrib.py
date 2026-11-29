"""GPU idle-gap attribution from an nsys sqlite export (rank 0).

GPU busy = union of kernel / memcpy / memset intervals. Every idle gap >= --min-us is attributed to what the host
was doing at the gap's midpoint: the CUDA runtime/driver API call in progress (CUPTI_ACTIVITY_KIND_RUNTIME), else
an OS runtime call in progress (OSRT_API: poll, futex, read, ...), else "host code (no API call)". Also reports the
kernel before / after the biggest gap classes, so a gap can be placed in the decode round.
Usage: python3 -I gap_attrib.py <prof.sqlite> [--min-us 20] [--top 14]
"""
import bisect
import collections
import sqlite3
import sys

argv = sys.argv[1:]
path = argv.pop(0)
opt = {"--min-us": 20.0, "--top": 14}
while argv:
    k = argv.pop(0)
    opt[k] = type(opt[k])(argv.pop(0))
db = sqlite3.connect(path)
S = dict(db.execute("select id, value from StringIds"))


def rows(sql):
    try:
        return db.execute(sql).fetchall()
    except sqlite3.OperationalError:
        return []


iv = []
for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    if t == "CUPTI_ACTIVITY_KIND_KERNEL":
        iv += [(s, e, S.get(n, "?")) for s, e, n in rows(f"select start, end, shortName from {t}")]
    else:
        iv += [(s, e, t.split("_")[-1].lower()) for s, e in rows(f"select start, end from {t}")]
iv.sort()
span0, span1 = iv[0][0], max(e for _, e, _ in iv)
gaps, cur_end, prev_name = [], iv[0][1], iv[0][2]
for s, e, n in iv[1:]:
    if s > cur_end:
        gaps.append((cur_end, s, prev_name, n))
    if e > cur_end:
        cur_end, prev_name = e, n
total = span1 - span0
idle = sum(b - a for a, b, _, _ in gaps)
big = [g for g in gaps if (g[1] - g[0]) >= opt["--min-us"] * 1000]
print(f"span {total / 1e6:.1f} ms | idle {idle / 1e6:.1f} ms ({100 * idle / total:.1f}%) | gaps {len(gaps)}, "
      f">= {opt['--min-us']:g} us: {len(big)} holding {sum(b - a for a, b, _, _ in big) / 1e6:.1f} ms")

# host activity, per thread, sorted by start
api = [(s, e, S.get(n, "?"), tid) for s, e, n, tid in rows(
    "select start, end, nameId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")]
api.sort()
osrt = [(s, e, S.get(n, "?"), tid) for s, e, n, tid in rows("select start, end, nameId, globalTid from OSRT_API")]
osrt.sort()
api_starts = [a[0] for a in api]
os_starts = [a[0] for a in osrt]


def active(lst, starts, t):
    """Calls in progress at time t (scan back from the last start <= t; calls are short so a window suffices)."""
    i = bisect.bisect_right(starts, t) - 1
    out = []
    while i >= 0 and len(out) < 4 and t - lst[i][0] < 5e9:
        s, e, n, tid = lst[i]
        if e >= t:
            out.append((n, tid))
        i -= 1
    return out


by = collections.Counter()
cnt = collections.Counter()
edges = collections.defaultdict(collections.Counter)
for a, b, before, after in big:
    mid = (a + b) // 2
    act = active(api, api_starts, mid)
    if act:
        # prefer a blocking call over launch calls if several threads are in calls
        names = sorted({n for n, _ in act}, key=lambda n: ("ync" not in n and "emcpy" not in n, n))
        key = "CUDA: " + names[0]
    else:
        o = active(osrt, os_starts, mid)
        key = ("OS: " + sorted({n for n, _ in o})[0]) if o else "host code (no API call)"
    by[key] += b - a
    cnt[key] += 1
    edges[key][(before[:38], after[:38])] += b - a
print(f"\n{'attributed to':52s} {'ms':>8s} {'share':>6s} {'n':>6s}")
for k, v in by.most_common(opt["--top"]):
    print(f"{k[:52]:52s} {v / 1e6:8.1f} {100 * v / total:5.1f}% {cnt[k]:6d}")
print("\nbiggest classes: kernel before -> kernel after (ms)")
for k, _ in by.most_common(4):
    print(f"  [{k[:60]}]")
    for (bf, af), v in edges[k].most_common(4):
        print(f"     {bf:38s} -> {af:38s} {v / 1e6:7.1f}")
hist = collections.Counter()
for a, b, _, _ in gaps:
    us = (b - a) / 1000
    hist["<5us" if us < 5 else "5-20us" if us < 20 else "20-100us" if us < 100 else "0.1-1ms" if us < 1000 else ">=1ms"] += b - a
print("\nidle by gap size (ms):", {k: round(v / 1e6, 1) for k, v in sorted(hist.items())})
