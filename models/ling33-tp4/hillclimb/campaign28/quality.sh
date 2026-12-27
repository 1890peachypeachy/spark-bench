#!/bin/bash
set -uo pipefail
cd ~/ling33/day26 || exit 1
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$1
echo "LOG=$LOG"
echo "START_UTC=$(date -u +%FT%TZ)"
echo "START_PT=$(date +%FT%T%z)"
python3 - "$LOG" "$2" <<'PY' 2>&1
import sys, os, subprocess, json, time
logbase = sys.argv[1]
SANDBOX_IMAGE = "ling33-sparknet:v1"
_orig_run = subprocess.run
SANDBOXED = {"n": 0}
def sandboxed_run(args, **kwargs):
    if (isinstance(args, (list, tuple)) and len(args) == 2
            and args[0] == sys.executable and str(args[1]).endswith(".py")):
        script = os.path.abspath(args[1])
        SANDBOXED["n"] += 1
        cmd = ["docker", "run", "--rm", "--user", "1000:1000", "--network", "none", "--cap-drop", "ALL", "--pids-limit", "64", "--cpus", "2",
               "--security-opt", "no-new-privileges", "--memory", "2g",
               "-v", f"{script}:/work/script.py:ro",
               "--entrypoint", "python3", SANDBOX_IMAGE, "/work/script.py"]
        return _orig_run(cmd, capture_output=kwargs.get("capture_output", False),
                         text=kwargs.get("text", False), timeout=max(kwargs.get("timeout") or 0, 120))
    return _orig_run(args, **kwargs)
subprocess.run = sandboxed_run
import quality_check as qc
sys.argv = ["quality_check.py", "--base-url", "http://127.0.0.1:8899/v1",
            "--model", "Ling-3.3-flash", "--tag", sys.argv[2],
            "--out", logbase + ".json"]
print("EXCLUSIONS: none - all 16 tasks run; 4 generated-Python tasks sandboxed")
print("SANDBOX: docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --memory 2g -v <script>:/work/script.py:ro --entrypoint python3 ling33-sparknet:v1")
print("SANDBOXED_CALLS:", SANDBOXED["n"])
qc.main()
print("SANDBOXED_CALLS_FINAL:", SANDBOXED["n"])
PY
rc=$?
echo "QC_EXIT=$rc"
echo "END_UTC=$(date -u +%FT%TZ)"
echo "END_PT=$(date +%FT%T%z)"
echo "JSON=$LOG.json"
echo "LOGFILE=$LOG.log"
