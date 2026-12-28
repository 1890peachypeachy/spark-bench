#!/usr/bin/env python3
"""Guarded head-to-head orchestrator. Runs detached on spark1 (NemoChonk head, Ling rank 1).

runner.py dryrun    prove reachability, restore preconditions and both launch plans; changes nothing
runner.py run       drain, Ling suite, NemoChonk suite(s), always restore
runner.py restore   idempotent: NemoChonk down, ORIGINAL Ling containers up (ranks 1,2,3,0), alias up, smoke
Env: H2H_LING="user@fabric-ip local user@fabric-ip user@fabric-ip" (Ling ranks 0..3; 'local' is this host).
"""
import concurrent.futures as cf
import fcntl
import json
import os
import subprocess as sp
import sys
import threading
import time
from pathlib import Path

D = Path.home() / "h2h"
RUN = D / "run"
NEMO = Path.home() / "NemoChonk-Engine"
PREP = Path.home() / "nemochonk-prep"
HOSTS = os.environ.get("H2H_LING", "").split()
C = "ling33-tp4"
ARM = "d26k5_il5_opt1"
ALIAS = "ling33-alias.service"
NEMO_C = "nemochonk-flash-tp4"
NEMO_PORT = 8890
PORTS = "( sport = :8899 or sport = :29551 or sport = :8890 or sport = :29591 or sport = :29592 or sport = :2052 or sport = :2053 )"


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def run(r, cmd, t=90, check=True):
    h = HOSTS[r]
    argv = ["bash", "-c", cmd] if h == "local" else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", h, cmd]
    p = sp.run(argv, capture_output=True, text=True, timeout=t, errors="replace")
    if check and p.returncode:
        raise RuntimeError(f"rank {r} rc={p.returncode} cmd={cmd[:140]!r}: {(p.stderr or p.stdout)[-400:]}")
    return p.stdout.strip()


def all4(fn):
    with cf.ThreadPoolExecutor(4) as e:
        return list(e.map(fn, range(4)))


def state(r, name=C):
    return run(r, f"docker ps -a --no-trunc --filter 'name=^/{name}$' --format '{{{{.ID}}}} {{{{.Label \"arm\"}}}} {{{{.State}}}}'").split()


def chat(url_expr, model):
    """Smoke on rank 0's host; url_expr may be shell-expanded there."""
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": "Return only the product of 17 and 23."}]})
    out = run(0, f"curl -fsS --max-time 120 {url_expr}/v1/chat/completions -H 'Content-Type: application/json' -d '{body}'", 150)
    ans = json.loads(out)["choices"][0]["message"]["content"] or ""
    if "391" not in ans:
        raise RuntimeError(f"smoke answer {ans!r}")


def smoke():
    chat("http://127.0.0.1:8899", "Ling-3.3-flash")


def alias_smoke():
    url = "http://$(systemctl --user show " + ALIAS + " -p Environment --value | tr ' ' '\\n' | sed -n 's/^LING_BIND=//p')"
    chat(url, "GLM-5.3-Flash-EXL3")


def free_check(r):
    out = run(r, "awk '/MemAvailable:/{print $2}' /proc/meminfo; free -m | awk '/Swap:/{print $3}'; "
                 f"nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l; ss -Htl '{PORTS}' | wc -l")
    avail, swap, apps, ports = [int(x) for x in out.split()]
    return avail >= 108 * 1024 * 1024 and swap < 1024 and apps == 0 and ports == 0, {"avail_GiB": avail >> 20, "swap_MB": swap, "gpu_apps": apps, "ports": ports}


def wait_free(tag):
    for _ in range(48):
        res = all4(free_check)
        if all(x[0] for x in res):
            log("clear", tag, [x[1] for x in res])
            return
        all4(lambda r: run(r, "sync; sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true", 60))
        time.sleep(5)
    raise RuntimeError(f"memory/ports not clear after {tag}: {[x[1] for x in res]}")


def busy_units():
    return [u for u in ("nemochonk-download", "nemochonk-finalize") if sp.run(["systemctl", "--user", "is-active", "-q", u]).returncode == 0]


BG = ("nemochonk-download", "nemochonk-finalize")


def freeze_log(msg):
    log(msg)
    with (D / "freeze.log").open("a") as f:
        f.write(f"{time.time():.0f} {time.strftime('%F %T')} {msg}\n")


def freeze(unit):
    if unit in busy_units():
        p = sp.run(["systemctl", "--user", "freeze", unit], capture_output=True, text=True, timeout=60)
        freeze_log(f"freeze {unit} rc={p.returncode} {p.stderr.strip()[:200]}")


def thaw(unit):
    out = sp.run(["systemctl", "--user", "show", unit, "-p", "FreezerState", "--value"], capture_output=True, text=True, timeout=60).stdout.strip()
    if out and out != "running":
        p = sp.run(["systemctl", "--user", "thaw", unit], capture_output=True, text=True, timeout=60)
        freeze_log(f"thaw {unit} rc={p.returncode} {p.stderr.strip()[:200]}")


def thaw_all():
    for u in BG:
        try:
            thaw(u)
        except Exception as e:  # thawing must never block the restore
            log("thaw failed", u, repr(e))


def pca_running():
    return sp.run(["pgrep", "-f", "[b]uild_pca_head.py"], capture_output=True).returncode == 0


def build_pca():
    """finalize.sh's exact capped CPU-only build. finalize is frozen meanwhile so only one build can run."""
    out = Path.home() / "models/hf/NemoChonk-Flash-422B-A24B-Preview/nc_pca256.bin"
    try:
        freeze("nemochonk-finalize")
        while pca_running():
            time.sleep(15)
        if out.exists() and out.stat().st_size:
            log("PCA sidecar already present")
            return
        t = time.time()
        cmd = (f'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 -p CPUWeight=10 -- '
               f'taskset -c 0-4,10-14 choom -n 1000 -- nice -n 19 .venv/bin/python scripts/build_pca_head.py --model-dir "{out.parent}" --out "{out}.tmp" --rank 256 '
               f'> "{PREP}/pca.log" 2>&1 && mv "{out}.tmp" "{out}"')
        rc = sp.run(["bash", "-c", cmd], cwd=NEMO, timeout=3600).returncode
        log("PCA build rc", rc, round(time.time() - t), "s")
    except Exception as e:
        log("PCA build FAILED", repr(e)[:300])
    finally:
        thaw("nemochonk-finalize")


def counts():
    out = run(0, "curl -fsS --max-time 8 http://127.0.0.1:8899/metrics")
    n = 0.0
    for line in out.splitlines():
        if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{")):
            n += float(line.rsplit(" ", 1)[1])
    return n


def drain(limit=3600, quiet=15):
    end, since, last = time.time() + limit, None, 0
    while time.time() < end:
        if (D / "STOP").exists():
            raise RuntimeError("stop requested")
        n = counts()
        since = (since or time.time()) if n == 0 else None
        if since and time.time() - since >= quiet:
            return
        if time.time() - last > 300:
            log("draining, in flight:", n)
            last = time.time()
        time.sleep(3)
    raise RuntimeError("Ling never idle; production left untouched")


def originals():
    return json.loads((RUN / "original.json").read_text())


def preflight():
    states = all4(state)
    if not all(x[1:] == [ARM, "running"] for x in states):
        raise RuntimeError(f"unexpected Ling state {states}")
    if run(0, "systemctl --user is-active " + ALIAS) != "active":
        raise RuntimeError("alias not active")
    pol = all4(lambda r: run(r, f"docker inspect {C} --format '{{{{.HostConfig.RestartPolicy.Name}}}}'"))
    if set(pol) != {"no"}:
        raise RuntimeError(f"restart policy {pol}")
    smoke()
    alias_smoke()
    nemo_left = all4(lambda r: state(r, NEMO_C))
    if any(nemo_left):
        raise RuntimeError(f"NemoChonk containers already exist {nemo_left}")
    log("preflight OK", [x[0][:12] for x in states])
    return [x[0] for x in states]


def nemo_down():
    env = dict(os.environ, STOP_NFS="1", NO_ANIM="1", NO_COLOR="1")
    for q in ("lossless", "fitq"):
        if q == "fitq" and not (RUN / "fitq_started").exists():
            continue
        p = sp.run(["./stop-flash-tp4.sh"], cwd=NEMO, env=dict(env, QUANT=q), capture_output=True, text=True, timeout=600)
        log("nemo stop", q, "rc", p.returncode, p.stdout[-600:], p.stderr[-300:])
    all4(lambda r: run(r, f"docker rm -f {NEMO_C} >/dev/null 2>&1 || true", 90))


def ready(minutes=30):
    end = time.time() + minutes * 60
    while time.time() < end:
        if not all(x[1:] == [ARM, "running"] for x in all4(state)):
            return False
        if run(0, "curl -fsS --max-time 4 http://127.0.0.1:8899/health && echo up", check=False).endswith("up"):
            return True
        time.sleep(10)
    return False


def restore():
    thaw_all()
    if not (RUN / "isolated").exists() or (RUN / "restored").exists():
        log("restore: nothing to do")
        return
    log("RESTORE start")
    ids = originals()
    swapped = (RUN / "swapping").exists()
    if swapped:
        nemo_down()
        healthy = all(x[:1] == [ids[r]] and x[1:] == [ARM, "running"] for r, x in enumerate(all4(state))) and ready(1)
        if not healthy:
            all4(lambda r: run(r, f"docker stop -t 12 {ids[r]} >/dev/null", 90, check=False))
            try:
                wait_free("before Ling restart")
                for r in (1, 2, 3, 0):
                    run(r, f"docker start {ids[r]}", 120)
                if not ready():
                    raise RuntimeError("original containers did not become ready")
                smoke()
            except Exception as e:
                log("RESTORE originals failed, fresh opt1 launch:", repr(e)[:500])
                stamp = int(time.time())
                all4(lambda r: run(r, f"if docker inspect {C} >/dev/null 2>&1; then docker logs {C} > ~/h2h-failedrestore-{stamp}.log 2>&1; docker stop -t 12 {C}; docker rename {C} {C}-failedrestore-{stamp}; fi", 180, check=False))
                wait_free("before fresh launch")
                for r in (1, 2, 3, 0):
                    run(r, f"bash ~/ling33/kit/launch-exp.sh {r} {ARM}", 300)
                if not ready():
                    raise RuntimeError("fresh opt1 launch did not become ready")
    smoke()
    run(0, "systemctl --user start " + ALIAS)
    time.sleep(3)
    if run(0, "systemctl --user is-active " + ALIAS) != "active":
        raise RuntimeError("alias failed to start")
    alias_smoke()
    (RUN / "restored").touch()
    log("RESTORED opt1", [x[0][:12] for x in all4(state)], "alias smoke OK")


class Sampler(threading.Thread):
    """Clocks and memory on all ranks. Trips `low` if any node has under 3 GiB available twice running."""

    def __init__(self, path, guard=None):
        super().__init__(daemon=True)
        self.path, self.stop, self.guard = path, threading.Event(), guard

    def run(self):
        cmd = ("echo $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader,nounits | tr -d ,) "
               "$(awk '/MemAvailable:/{print $2}' /proc/meminfo)")
        low = [0] * 4
        with open(self.path, "a") as f:
            while not self.stop.is_set():
                for r in range(4):
                    try:
                        line = run(r, cmd, 20)
                        f.write(f"{time.time():.0f} {r} {line}\n")
                        low[r] = low[r] + 1 if int(line.split()[-1]) < 3 * 1024 * 1024 else 0
                        if low[r] >= 2 and self.guard:
                            f.write(f"# LOW MEMORY rank {r}, stopping\n")
                            log("LOW MEMORY rank", r)
                            self.guard()
                            self.guard = None
                    except Exception as e:  # sampling must never stop the run
                        f.write(f"# rank {r} sample failed {type(e).__name__}\n")
                f.flush()
                self.stop.wait(8)


def speed_then_rest(arm, profile, model, host_rank, base, rest, between=None):
    """Timed speed first with the download frozen, then the untimed sections with it running."""
    if host_rank == 0:
        drain(900, 30)  # no foreign requests before timing
    try:
        for u in BG:
            freeze(u)
        harness(arm, profile, model, host_rank, base, "speed", 3600)
    finally:
        thaw_all()
    if between:
        between()
    harness(arm, profile, model, host_rank, base, rest, int(2.5 * 3600))


def harness(arm, profile, model, host_rank, base, sections, limit):
    out = RUN / arm
    out.mkdir(exist_ok=True)
    cmd = (f"cd ~/h2h && timeout {limit} python3 -B harness.py --profile {profile} --model {model} --base {base} "
           f"--out ~/h2h/run/{arm} --sections {sections}")
    active = {"at_start": busy_units(), "pca_at_start": pca_running(), "start": time.time()}
    argv = ["bash", "-c", cmd] if HOSTS[host_rank] == "local" else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOSTS[host_rank], cmd]
    with (out / "harness.log").open("a") as f:
        rc = sp.run(argv, stdout=f, stderr=sp.STDOUT, timeout=limit + 120).returncode
    if HOSTS[host_rank] != "local":
        sp.run(["scp", "-q", "-r", f"{HOSTS[host_rank]}:h2h/run/{arm}/.", str(out)], check=True, timeout=300)
    active.update(at_end=busy_units(), end=time.time())
    (out / f"meta-{sections.split(',')[0]}.json").write_text(json.dumps({"rc": rc, "background_units": active, "sections": sections}))
    log(arm, "harness rc", rc)
    return rc


def nemo_arm(arm, quant, model):
    env = dict(os.environ, HOST="127.0.0.1", PORT=str(NEMO_PORT), NO_ANIM="1", NO_COLOR="1", AUTO_DOWNLOAD="0", ENGINE_TIMEOUT="1800", HTTP_TIMEOUT="120")
    out = RUN / arm
    out.mkdir(exist_ok=True)
    for attempt in (1, 2):
        wait_free(f"before {arm} launch {attempt}")
        sampler = Sampler(out / "clocks.txt", guard=nemo_down)
        sampler.start()
        try:
            t = time.time()
            with (out / f"launch{attempt}.log").open("w") as f:
                rc = sp.run(["./start-flash-tp4.sh", quant], cwd=NEMO, env=env, stdout=f, stderr=sp.STDOUT, timeout=2400).returncode
            if rc:
                raise RuntimeError(f"start rc={rc}: " + (out / f"launch{attempt}.log").read_text()[-900:])
            listen = all4(lambda r: run(r, "ss -Htln | awk '{print $4}' | grep -E ':(8890|29591|29592|2052|2053)$' | tr '\\n' ' '", check=False))
            log(arm, "READY", round(time.time() - t), "s; listeners", listen)
            def bad_listen(line):
                for tok in line.split():
                    if tok in ("0.0.0.0:8890", "*:8890", "[::]:8890"):
                        return True
                    if ":2052" in tok:
                        host = tok.rsplit(":", 1)[0].strip("[]")
                        if host.startswith("::ffff:"):
                            host = host[len("::ffff:"):]
                        if not host.startswith("10.73."):
                            return True
                return False
            if any(bad_listen(x) for x in listen):
                raise RuntimeError(f"unexpected exposure {listen}")
            (out / "ready.json").write_text(json.dumps({"load_s": round(time.time() - t), "listeners": listen, "attempt": attempt}))
            speed_then_rest(arm, "nemo", model, 1, f"http://127.0.0.1:{NEMO_PORT}", "quality,agents,vision")
            return
        except Exception as e:
            log(arm, "attempt", attempt, "FAILED", repr(e)[:900])
            (out / "FAILED").write_text(repr(e))
        finally:
            sampler.stop.set()
            sampler.join(90)
            docker_logs = f"docker logs {NEMO_C} 2>&1 | tail -n 3000"
            for r in range(4):
                (out / f"engine-rank{(2, 0, 1, 3)[r]}.log").write_text(run(r, docker_logs, 120, check=False))
            nemo_down()


def campaign():
    RUN.mkdir(exist_ok=False)
    ids = preflight()
    (RUN / "original.json").write_text(json.dumps(ids))
    (RUN / "isolated").touch()
    try:
        how = json.loads(run(0, "python3 -B ~/h2h/drain_stop.py", 480))
        (RUN / "drain.json").write_text(json.dumps(how))
        log("OUTAGE START: alias stopped;", how)
        drain(900, 10)  # let anything still in the engine finish
        if os.environ.get("H2H_SKIP_LING") == "1":
            log("H2H_SKIP_LING=1: skipping ling arm (already completed in run.ling-done)")
        else:
            sampler = Sampler(RUN / "ling-clocks.txt")
            sampler.start()
            try:
                pca = threading.Thread(target=build_pca)
                speed_then_rest("ling", "ling", "Ling-3.3-flash", 0, "http://127.0.0.1:8899", "quality,agents", between=pca.start)
            finally:
                sampler.stop.set()
                sampler.join(90)
            if pca.ident:
                pca.join()
        (RUN / "swapping").touch()
        all4(lambda r: run(r, f"docker stop -t 12 {ids[r]}", 90))
        log("Ling originals stopped and kept")
        nemo_arm("nemo", "lossless", "NemoChonk-Flash-422B")
        status = (PREP / "download.status").read_text()
        if " VERIFIED Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2" in status and not (D / "STOP").exists() and (RUN / "nemo" / "meta-quality.json").exists():
            for _ in range(20):  # finalize only copies the draft head and dry-runs after DONE
                if not busy_units():
                    break
                time.sleep(15)
            (RUN / "fitq_started").touch()
            nemo_arm("fitq", "fitq", "NemoChonk-Flash-422B-FITQ2-3.5bpw")
        else:
            log("FITQ arm skipped: pending (not VERIFIED when lossless ended) or lossless arm did not run")
    finally:
        restore()
        log("OUTAGE END")


def dryrun():
    ids = preflight()
    log("dryrun: originals", [i[:12] for i in ids])
    log("dryrun: restore would run `docker start <id>` on ranks 1,2,3,0, then start", ALIAS)
    log("dryrun: fallback launcher present", all4(lambda r: run(r, f"bash -n ~/ling33/kit/launch-exp.sh && test -f ~/ling33/kit/exp/{ARM}.env && docker inspect {ids[r]} --format ok")))
    log("dryrun: free_check now", [x[1] for x in all4(free_check)])
    env = dict(os.environ, HOST="127.0.0.1", PORT=str(NEMO_PORT), NO_ANIM="1", NO_COLOR="1", DRY_RUN="1", AUTO_DOWNLOAD="0")
    p = sp.run(["./start-flash-tp4.sh", "lossless"], cwd=NEMO, env=env, capture_output=True, text=True, timeout=300)
    (D / "dryrun-nemo.log").write_text(p.stdout + p.stderr)
    log("dryrun: nemo plan rc", p.returncode, [l for l in p.stdout.splitlines() if "LISTEN" in l or "NFS " in l])
    log("dryrun: stop script rc", sp.run(["./stop-flash-tp4.sh", "-h"], cwd=NEMO, capture_output=True).returncode)
    saved = RUN
    log("dryrun: restore() with nothing isolated is a no-op:", not (saved / "isolated").exists())


if __name__ == "__main__":
    mode = sys.argv[1]
    D.mkdir(exist_ok=True)
    assert len(HOSTS) == 4, "set H2H_LING"
    lock = open(D / "lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | (0 if mode == "restore" else fcntl.LOCK_NB))
    if mode == "run":
        # Also hold Ling's own campaign lock on spark3 for the life of this process.
        holder = sp.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOSTS[0],
                           "exec 9>>~/ling33/lock; flock -n 9 || exit 1; echo held; cat >/dev/null"], stdin=sp.PIPE, stdout=sp.PIPE, text=True)
        assert holder.stdout.readline().strip() == "held", "spark3 ling33 lock busy"
        campaign()
    elif mode == "dryrun":
        dryrun()
    elif mode == "restore":
        restore()
    else:
        sys.exit(2)
