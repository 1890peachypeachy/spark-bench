#!/usr/bin/env python3
"""Guarded detached runner for Ling TP4 campaign28. Runs on the head (spark3).

runner28.py preflight   read-only checks
runner28.py run         drain, swap arms, benchmark, always restore
runner28.py restore     idempotent recovery to the original opt1 containers and alias
Workers are reached over the RoCE subnet only.
"""
import concurrent.futures as cf
import fcntl
import json
import os
import subprocess as sp
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path.home() / "ling33"
D = ROOT / "campaign28"
KIT = D / "kit"
RUN = D / "run"
# Addresses stay out of the repo: LING_WORKERS="user@fabric-ip ..." (ranks 1-3), LING_ALIAS_URL="http://host:port".
HOSTS = [None] + os.environ.get("LING_WORKERS", "worker1 worker2 worker3").split()
C = "ling33-tp4"
BASE_ARM = "d26k5_il5_opt1"
ARMS = ["c28_a", "c28_b7168", "c28_csa128", "c28_prob", "c28_a2"]
ALIAS = "ling33-alias.service"
ALIAS_URL = os.environ.get("LING_ALIAS_URL", "http://alias-host:8888")
U = "http://127.0.0.1:8899"
MIN_AVAIL_KB = 115343360


def log(*a):
    line = " ".join([time.strftime("%F %T")] + [str(x) for x in a])
    print(line, flush=True)


def run(r, cmd, t=90):
    argv = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOSTS[r], cmd] if r else ["bash", "-c", cmd]
    p = sp.run(argv, capture_output=True, text=True, timeout=t)
    if p.returncode:
        raise RuntimeError(f"rank {r} rc={p.returncode} cmd={cmd[:120]!r}: {(p.stderr or p.stdout)[-400:]}")
    return p.stdout.strip()


def all4(fn):
    with cf.ThreadPoolExecutor(4) as e:
        return list(e.map(fn, range(4)))


def state(r):
    return run(r, "docker ps -a --no-trunc --filter 'name=^/ling33-tp4$' --format '{{.ID}} {{.Label \"arm\"}} {{.State}}'").split()


def get(url, t=8):
    return urllib.request.urlopen(url, timeout=t).read().decode()


def counts():
    n = {"running": 0.0, "waiting": 0.0, "done": 0.0}
    for line in get(U + "/metrics").splitlines():
        for key, pre in (("running", "vllm:num_requests_running{"), ("waiting", "vllm:num_requests_waiting{"),
                         ("done", "vllm:request_success_total{")):
            if line.startswith(pre):
                n[key] += float(line.rsplit(" ", 1)[1])
    return n


def drain(limit=2700, quiet=30):
    end, since, done = time.time() + limit, None, None
    while time.time() < end:
        n = counts()
        if n["running"] == 0 and n["waiting"] == 0 and n["done"] == done:
            since = since or time.time()
            if time.time() - since >= quiet:
                return
        else:
            since = None
        done = n["done"]
        time.sleep(2)
    raise RuntimeError("lane never idle")


def smoke(url=U, model="Ling-3.3-flash"):
    body = {"model": model, "temperature": 0, "max_tokens": 20, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Return only the product of 17 and 23."}]}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    ans = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"]
    if "391" not in ans:
        raise RuntimeError(f"smoke answer {ans!r}")


def mem_preflight(r):
    out = run(r, "awk '/MemAvailable:/{print $2}' /proc/meminfo; free -m|awk '/Swap:/{print $3}'; "
                 "nvidia-smi --query-compute-apps=pid --format=csv,noheader|wc -l; ss -Htl 'sport = :8899 or sport = :29551'|wc -l")
    avail, swap, apps, ports = [int(x) for x in out.split()]
    return avail >= MIN_AVAIL_KB and swap < 1024 and apps == 0 and ports == 0, (avail, swap, apps, ports)


def wait_free():
    for _ in range(36):
        res = all4(mem_preflight)
        if all(x[0] for x in res):
            log("memory preflight OK (availKB,swapMB,apps,ports)", [x[1] for x in res])
            return
        time.sleep(5)
    raise RuntimeError(f"memory preflight failed {res}")


FILES = "launch-exp.sh *.py exp/*.env"


def preflight():
    if run(0, "systemctl --user is-active " + ALIAS) != "active":
        raise RuntimeError("alias not active")
    states = all4(state)
    if not all(x[1:] == [BASE_ARM, "running"] for x in states):
        raise RuntimeError(f"unexpected lane state {states}")
    # Each node built its own image, so IDs differ; compare base image and contents instead.
    images = all4(lambda r: run(r, "set -e; docker image inspect ling33-base:dev845 --format '{{.Id}}'; "
                                   "docker run --rm --network none --entrypoint sh ling33-sparknet:v1 -c "
                                   "'find /opt/sparknet -type f ! -path \"*/.git/*\" ! -name \"*.pyc\" | sort | xargs sha256sum; pip list 2>/dev/null' | sha256sum", 240))
    if len(set(images)) != 1:
        raise RuntimeError(f"image content mismatch {images}")
    kits = all4(lambda r: run(r, f"set -e; cd ~/ling33/campaign28/kit; bash -n launch-exp.sh; sha256sum {FILES} | sha256sum"))
    orig = all4(lambda r: run(r, "cd ~/ling33/kit; sha256sum launch-exp.sh exp/*opt1.env scheduler_il.py csa1225.py speculator.py fp8.py | sha256sum"))
    weights = all4(lambda r: run(r, "cd /var/tmp/models; test -f ling33-runtime/READY; "
                                    "find Ling-3.3-flash-NVFP4-FP8T Ling-3.3-flash-dspark-7516999 -maxdepth 1 -type f -name '*.safetensors' -printf '%f %s\\n' | sort | sha256sum"))
    for name, vals in (("campaign kit", kits), ("live kit", orig), ("weights", weights)):
        if len(set(vals)) != 1:
            raise RuntimeError(f"{name} differs across ranks {vals}")
    smoke()
    log("preflight OK image-content", images[0].split()[-2][:12], "kit", kits[0][:12], "weights", weights[0][:12])
    return [x[0] for x in states]


class Sampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.stop = path, threading.Event()

    def run(self):
        cmd = ("echo $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader,nounits | tr -d ,) "
               "$(awk '/MemAvailable:/{print $2}' /proc/meminfo) $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | head -1)")
        with open(self.path, "a") as f:
            f.write("epoch rank sm_mhz temp_c util mem_avail_kb gpu_mib\n")
            while not self.stop.is_set():
                for r in range(4):
                    try:
                        f.write(f"{time.time():.0f} {r} {run(r, cmd, 20)}\n")
                    except Exception as e:  # sampling must never stop the campaign
                        f.write(f"# rank {r} sample failed {type(e).__name__}\n")
                f.flush()
                self.stop.wait(8)


def archive(r, name):
    x = state(r)
    if not x:
        return
    if x[2] == "running":
        run(r, "docker stop -t 12 " + x[0], 60)
    run(r, f"docker rename {x[0]} ling-c28-{name}-{x[0][:12]}")


def save_logs(d, tag):
    def one(r):
        if state(r):
            p = sp.run((["ssh", "-n", "-o", "BatchMode=yes", HOSTS[r]] if r else ["bash", "-c"]) + [f"docker logs {C} 2>&1"],
                       capture_output=True, text=True, errors="replace", timeout=120)
            (d / f"{tag}-rank{r}.log").write_text(p.stdout)
    all4(one)


def ready(arm, minutes=30):
    end = time.time() + minutes * 60
    while time.time() < end:
        if (RUN / "STOP").exists() and arm != BASE_ARM:
            raise RuntimeError("stop requested")
        if not all(x[1:] == [arm, "running"] for x in all4(state)):
            return False
        try:
            get(U + "/health", 4)
            return True
        except OSError:
            time.sleep(10)
    return False


def restore():
    if not (RUN / "isolated").exists() or (RUN / "restored").exists():
        return
    log("RESTORE start")
    ids = json.loads((RUN / "original.json").read_text())
    if (RUN / "swapping").exists():
        def back(r):
            x = state(r)
            if x and x[0] != ids[r]:
                archive(r, "leftover")
        all4(back)
        # A half-stopped multi-node group cannot rejoin: stop every original, then start them together.
        all4(lambda r: run(r, f"docker stop -t 12 {ids[r]}", 90))
        try:
            wait_free() if not all(state(r)[:1] == [ids[r]] for r in range(4)) else None
            for r in (1, 2, 3, 0):
                run(r, f"test -n \"$(docker ps -aq --no-trunc --filter name=^/{C}$ --filter id={ids[r]})\" || docker rename {ids[r]} {C}; docker start {ids[r]}", 120)
            if not ready(BASE_ARM):
                raise RuntimeError("original containers did not become ready")
            smoke()
        except Exception as e:
            log("RESTORE original failed, fresh opt1 launch:", e)
            all4(lambda r: archive(r, "failedrestore"))
            wait_free()
            for r in (1, 2, 3, 0):
                run(r, f"bash ~/ling33/kit/launch-exp.sh {r} {BASE_ARM}", 180)
            if not ready(BASE_ARM):
                raise RuntimeError("fresh opt1 launch did not become ready")
    smoke()
    run(0, "systemctl --user start " + ALIAS)
    time.sleep(3)
    if run(0, "systemctl --user is-active " + ALIAS) != "active":
        raise RuntimeError("alias failed to start")
    smoke(ALIAS_URL, "GLM-5.3-Flash-EXL3")
    (RUN / "restored").touch()
    log("RESTORED opt1", [x[:12] for x in (state(r)[0] for r in range(4))], "alias smoke OK")


def bench(arm, d):
    q = d / "quality"
    with (d / "quality.log").open("w") as f:
        sp.run(["bash", str(D / "quality.sh"), str(q), arm], stdout=f, stderr=sp.STDOUT, timeout=600, check=True)
    res = json.loads((d / "quality.json").read_text())
    log(arm, "quality", res["passed"], res["total"], [t["id"] for t in res["results"] if not t["passed"]])
    sampler = Sampler(d / "clocks.txt")
    sampler.start()
    try:
        with (d / "bench.log").open("w") as f:
            sp.run(["python3", "-u", str(D / "bench28.py"), arm, str(d)], stdout=f, stderr=sp.STDOUT, timeout=5400, check=True)
    finally:
        sampler.stop.set()
        sampler.join(60)


def campaign(arms):
    RUN.mkdir(exist_ok=False)
    ids = preflight()
    (RUN / "original.json").write_text(json.dumps(ids))
    log("waiting for idle lane before isolation")
    drain()
    (RUN / "isolated").touch()
    run(0, "systemctl --user stop " + ALIAS, 120)
    log("alias stopped")
    drain(600, 20)
    try:
        for arm in arms:
            if (RUN / "STOP").exists():
                break
            d = RUN / arm
            d.mkdir()
            if not (RUN / "swapping").exists():
                drain(300, 10)
                (RUN / "swapping").touch()
                for r in range(4):
                    run(r, f"docker stop -t 12 {ids[r]}", 90)
                    run(r, f"docker rename {ids[r]} ling-c28-orig-{ids[r][:12]}")
                log("originals stopped and kept")
            wait_free()
            log(arm, "launch")
            try:
                for r in (1, 2, 3, 0):
                    run(r, f"bash ~/ling33/campaign28/kit/launch-exp.sh {r} {arm}", 180)
                t = time.time()
                if not ready(arm):
                    raise RuntimeError("boot failed")
                log(arm, "READY", round(time.time() - t), "s")
                smoke()
                bench(arm, d)
                log(arm, "BENCH OK")
            except Exception as e:
                log(arm, "FAILED", repr(e)[:600])
                (d / "FAILED").write_text(repr(e))
                if arm == arms[0]:
                    raise
            finally:
                try:
                    save_logs(d, "engine")
                finally:
                    all4(lambda r: archive(r, arm))
        log("campaign arms finished")
    finally:
        restore()


if __name__ == "__main__":
    mode = sys.argv[1]
    D.mkdir(exist_ok=True)
    lock = open(ROOT / "lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | (0 if mode == "restore" else fcntl.LOCK_NB))
    if mode == "preflight":
        preflight()
    elif mode == "restore":
        restore()
    elif mode == "run":
        campaign(sys.argv[2:] or ARMS)
    else:
        sys.exit(2)
