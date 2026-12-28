#!/usr/bin/env python3
"""Offline grading of harness output. Model-written code runs only inside a network-less, read-only container.

grade.py RUNDIR ARM [ARM...]   -> RUNDIR/ARM/graded.json   (RUNDIR/ARM/{quality,agents,speed,vision}.jsonl)
grade.py RUNDIR --blind ARM... -> RUNDIR/blind.md + blind_key.json for the writing tasks
"""
import json
import os
import random
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import agents
import tasks

IMAGE = os.environ.get("SANDBOX_IMAGE", "python:3.12-slim")


def sandbox(code):
    cmd = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--user", "65534:65534", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--pids-limit", "64", "--memory", "1g", "--cpus", "1", "--entrypoint", "timeout", IMAGE, "20", "python3", "-I", "-"]
    p = subprocess.run(cmd, input=code, capture_output=True, text=True, timeout=120)
    if p.returncode == 125:
        raise RuntimeError("sandbox failed to start: " + p.stderr[-300:])
    return p.returncode == 0, p.stderr[-300:]


def load(path):
    """Last successful record per (id, rep); a key with only errors keeps its error."""
    out = {}
    if os.path.exists(path):
        for line in open(path):
            o = json.loads(line)
            k = (o["id"], o.get("rep", 0))
            if k not in out or not o.get("error"):
                out[k] = o
    return out


def grade_agent(t, run):
    try:
        v = t["grade"](run)
        if isinstance(v, tuple) and v[0] == "PY":
            return sandbox(v[1])[0]
        return bool(v)
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        return False


def arm(d):
    T = {t["id"]: t for t in tasks.QUALITY}
    G = {t["id"]: t for t in agents.TASKS}
    res = {"quality": [], "agents": []}
    for (i, rep), o in sorted(load(f"{d}/quality.jsonl").items()):
        ok = False if o.get("error") else tasks.grade(T[i], o, sandbox)
        res["quality"].append({"id": i, "rep": rep, "cat": T[i]["cat"], "ok": ok, "error": o.get("error"), "finish": o.get("finish"), "ct": o.get("ct"),
                               "rt": o.get("rt"), "wall": o.get("wall"), "tail": None if ok else (o.get("content") or "")[-300:],
                               "calls": None if ok else o.get("calls")})
    for (i, rep), o in sorted(load(f"{d}/agents.jsonl").items()):
        ok = False if o.get("error") else grade_agent(G[i], o)
        s = o.get("steps") or []
        res["agents"].append({"id": i, "rep": rep, "cat": G[i]["cat"], "ok": ok, "error": o.get("error"), "wall": o.get("wall"), "steps": len(s),
                              "ct": sum(x["ct"] or 0 for x in s), "rt": None if not s or s[0]["rt"] is None else sum(x["rt"] or 0 for x in s),
                              "pt_max": max([x["pt"] or 0 for x in s] or [0]), "finish": [x["finish"] for x in s],
                              "tail": None if ok else (o.get("final") or "")[-300:], "calls": None if ok else [[c[2], c[3]] for c in o.get("calls", [])]})
    res["speed"] = {k[0]: v for k, v in load(f"{d}/speed.jsonl").items()}
    res["vision"] = [v for _, v in sorted(load(f"{d}/vision.jsonl").items())]
    json.dump(res, open(f"{d}/graded.json", "w"), indent=1)
    for k in ("quality", "agents"):
        print(os.path.basename(d), k, sum(x["ok"] for x in res[k]), "/", len(res[k]), "errors", sum(bool(x["error"]) for x in res[k]))


def blind(run, arms):
    """Writing outputs, arm names replaced by shuffled letters."""
    items = []
    for a in arms:
        for (i, rep), o in load(f"{run}/{a}/agents.jsonl").items():
            t = next(t for t in agents.TASKS if t["id"] == i)
            if t["judge"] and not o.get("error"):
                sent = [c[3].get("body", "") for c in o["calls"] if c[2] == "send_email"]
                items.append((i, rep, a, sent[-1] if sent else o["final"]))
    random.Random(8317).shuffle(items)
    items.sort(key=lambda x: x[0])  # stable: stays shuffled inside each task
    md, key = [], {}
    for n, (i, rep, a, text) in enumerate(items):
        key[f"W{n:02d}"] = [i, rep, a]
        md.append(f"### W{n:02d} ({i})\n{text.strip()}\n")
    open(f"{run}/blind.md", "w").write("\n".join(md))
    json.dump(key, open(f"{run}/blind_key.json", "w"))
    print(len(items), "writing samples")


if __name__ == "__main__":
    run = sys.argv[1]
    if sys.argv[2] == "--blind":
        blind(run, sys.argv[3:])
    else:
        for a in sys.argv[2:]:
            arm(f"{run}/{a}")
