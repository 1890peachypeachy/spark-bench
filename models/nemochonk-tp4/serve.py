#!/usr/bin/env python3
"""NemoChonk (NC_QUANT, default lossless) in production on the four Sparks (runs on spark1, the head).

Starts the engine, watches it, restarts it if it freezes or dies, and after 3 failures in an hour puts the original
Ling containers back (the relay then forwards to them by itself).

serve.py            serve and watch        serve.py rollback   stop NemoChonk, start the original Ling containers
Env: H2H_LING (rank 0..3 ssh targets as in the head-to-head; 'local' is this host), NC_* tuning passed to the engine.
"""
import json
import os
import signal
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.home() / "h2h"))
import runner  # run(), all4(), state() over H2H_LING

D = Path.home() / "nemochonk-prod"
NEMO = Path.home() / "NemoChonk-Engine"
URL = "http://127.0.0.1:8890"
C = "nemochonk-flash-tp4"
STALL_S = int(os.environ.get("NC_STALL_S", "150"))
QUANT = os.environ.get("NC_QUANT", "lossless")  # or "fitq"


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def env():
    return dict(os.environ, HOST="127.0.0.1", PORT="8890", NO_ANIM="1", NO_COLOR="1", AUTO_DOWNLOAD="0",
                ENGINE_TIMEOUT="1800", HTTP_TIMEOUT="120")


def get(path, timeout=10):
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return r.read().decode()


def healthy():
    try:
        get("/health")
        return True
    except OSError:
        return False


def progress():
    """(requests running, token and finish counters) or None."""
    try:
        text = get("/metrics")
    except OSError:
        return None
    running, counters = 0.0, 0.0
    for line in text.splitlines():
        if line.startswith("vllm:num_requests_running"):
            running += float(line.rsplit(" ", 1)[1])
        elif line.startswith(("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:request_success_total")):
            counters += float(line.rsplit(" ", 1)[1])
    return running, counters


def stop():
    p = sp.run(["./stop-flash-tp4.sh"], cwd=NEMO, env=dict(env(), QUANT=QUANT, STOP_NFS="1"), capture_output=True, text=True, timeout=600)
    log("stop rc", p.returncode)
    runner.all4(lambda r: runner.run(r, f"docker rm -f {C} >/dev/null 2>&1 || true", 90))


def start():
    if any(runner.state(r)[-1:] == ["running"] for r in range(4)):
        raise SystemExit("Ling is running: refusing to load a second model")
    with (D / "launch.log").open("w") as f:
        rc = sp.run(["./start-flash-tp4.sh", QUANT], cwd=NEMO, env=env(), stdout=f, stderr=sp.STDOUT, timeout=2400).returncode
    if rc:
        raise RuntimeError(f"start rc={rc}: {(D / 'launch.log').read_text()[-600:]}")
    listening = sp.run("ss -Htln | awk '{print $4}'", shell=True, capture_output=True, text=True).stdout.split()
    if any(x in ("0.0.0.0:8890", "*:8890", "[::]:8890") for x in listening):
        stop()
        raise RuntimeError("engine API is not loopback only")
    log("READY")


def watch():
    """Returns why the engine needs a restart."""
    bad, last, since = 0, None, time.time()
    while True:
        time.sleep(15)
        bad = 0 if healthy() else bad + 1
        if bad >= 4:
            return "health check failed 4 times"
        p = progress()
        if p is None:
            continue
        running, counters = p
        if not running or counters != last:
            last, since = counters, time.time()
        elif time.time() - since >= STALL_S:
            return f"frozen: {int(running)} requests running, no progress for {int(time.time() - since)} s"


def save_incident(why):
    k = D / "incidents" / time.strftime("%Y%m%d-%H%M%S")
    k.mkdir(parents=True, exist_ok=True)
    (k / "why.txt").write_text(why)
    for r in range(4):
        (k / f"rank{r}.log").write_text(runner.run(r, f"docker logs -t {C} 2>&1 | tail -n 3000", 120, check=False))
    f = D / "incidents.json"
    all_ = json.loads(f.read_text()) if f.exists() else []
    all_.append({"at": time.time(), "why": why, "logs": str(k)})
    f.write_text(json.dumps(all_))
    return sum(time.time() - x["at"] < 3600 for x in all_)


def rollback():
    ids = json.loads((Path.home() / "h2h/run/original.json").read_text())
    log("ROLLBACK to Ling")
    stop()
    sp.run(["systemctl", "--user", "stop", "nemochonk-tunnel.service"], check=False)
    for r in (1, 2, 3, 0):
        runner.run(r, f"docker start {ids[r]}", 120)
    log("Ling containers started; the relay forwards to them once they are ready")


def serve():
    D.mkdir(exist_ok=True)

    def term(*_):
        log("stopping")
        stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, term)
    if healthy():
        log("engine already up: watching it")
    else:
        stop()
        start()
    while True:
        why = watch()
        log("INCIDENT", why)
        recent = save_incident(why)
        if recent >= 3:
            rollback()
            return
        stop()
        try:
            start()
        except RuntimeError as e:
            log("restart failed", str(e)[:400])
            save_incident("restart failed: " + str(e)[:400])
            rollback()
            return


if __name__ == "__main__":
    rollback() if sys.argv[1:] == ["rollback"] else serve()
