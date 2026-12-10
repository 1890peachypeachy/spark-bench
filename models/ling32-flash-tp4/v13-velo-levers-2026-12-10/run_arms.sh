#!/usr/bin/env bash
# v13 arm runner. Runs ON spark3 (head), detached in tmux. Usage: run_arms.sh <arm> [<arm> ...]
# Each arm: stop all ranks -> launch exp launcher on :8899 (workers 3,2,1 then head 0) -> wait ready
# -> hc_bench + lc_bench -> save logs. STOP file in $R aborts before the next arm.
# Does NOT restore production; restore is a separate, explicit step.
set -uo pipefail
KIT='~/recipe-db/Ling-3.2-flash-NVFP4-4x-DGX-Spark'
R=~/ling32-v13
CTN=vllm_ling32flash
PORT=8899
declare -A H=( [1]=spark@10.73.0.1 [2]=spark2@10.73.0.2 [3]=spark4@10.73.0.4 )
log(){ echo "$(date '+%F %T') $*" | tee -a "$R/ledger.log"; }
on(){ local r=$1; shift; if [ "$r" = 0 ]; then bash -c "$*"; else ssh -o BatchMode=yes -o ConnectTimeout=10 "${H[$r]}" "$*"; fi; }

stop_all(){
  for r in 0 1 2 3; do on $r "docker rm -f $CTN >/dev/null 2>&1 || true" & done; wait
  sleep 5
  for r in 0 1 2 3; do on $r "docker ps --format '{{.Names}}' | grep -q '^$CTN\$'" && { log "WARN $CTN still on rank $r"; on $r "docker rm -f $CTN"; }; done
}

drain_prod(){  # wait (max 10 min) until production :8888 has nothing running, then go anyway
  local i=0
  while [ $i -lt 60 ]; do
    run=$(curl -s -m 5 localhost:8888/metrics 2>/dev/null | awk '/^vllm:num_requests_running\{/{print $2}' | head -1)
    [ -z "$run" ] && return 0
    [ "${run%.*}" = 0 ] && return 0
    sleep 10; i=$((i+1))
  done
  log "drain timeout (running=$run), proceeding"
}

run_arm(){
  local arm=$1 d="$R/$1"; mkdir -p "$d"
  [ -f "$R/STOP" ] && { log "STOP file present, skipping $arm"; return 1; }
  log "=== ARM $arm: stop"
  stop_all
  for r in 3 2 1 0; do
    on $r "cd $KIT && ./launch-exp.sh $r $arm" > "$d/launch-r$r.log" 2>&1 || { log "ARM $arm launch FAIL rank $r: $(tail -3 $d/launch-r$r.log | tr '\n' ' ')"; stop_all; return 1; }
  done
  log "ARM $arm launched, waiting for :$PORT"
  local t0=$(date +%s) ok=0 i=0
  while [ $(( $(date +%s) - t0 )) -lt 1800 ]; do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 localhost:$PORT/v1/models)" = 200 ]; then ok=1; break; fi
    if ! docker ps --format '{{.Names}}' | grep -q "^$CTN\$"; then log "ARM $arm head exited during boot"; break; fi
    i=$((i+1)); if [ $((i % 3)) = 0 ] && [ $i -le 36 ]; then for r in 1 2 3; do on $r "sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true" & done; wait; fi
    sleep 15
  done
  docker logs $CTN > "$d/head-boot.log" 2>&1
  for r in 1 2 3; do on $r "docker logs $CTN 2>&1 | tail -150" > "$d/rank$r-tail.log" 2>&1; done
  if [ $ok != 1 ]; then log "ARM $arm BOOT FAIL after $(( $(date +%s) - t0 ))s: $(grep -E 'Error|error|raise' $d/head-boot.log | tail -3 | tr '\n' ' ' | cut -c1-600)"; stop_all; return 1; fi
  local kv; kv=$(grep -oE 'GPU KV cache size: [0-9,]+ tokens' "$d/head-boot.log" | tail -1)
  log "ARM $arm READY in $(( $(date +%s) - t0 ))s; $kv"
  python3 "$R/hc_bench.py" "http://localhost:$PORT" "$arm" > "$d/hc.log" 2>&1; log "ARM $arm hc rc=$? $(grep -E 'GATES|C1 mean|PF16K' $d/hc.log | tr '\n' ' ' | cut -c1-400)"
  python3 "$R/lc_bench.py" "http://localhost:$PORT" "$arm" > "$d/lc.log" 2>&1; log "ARM $arm lc rc=$?"
  docker logs --since 60m $CTN > "$d/head-run.log" 2>&1
  python3 - "$d" "$arm" "$kv" <<'PY'
import json,sys
d,arm,kv=sys.argv[1:4]
def grab(f):
    try:
        for l in open(f"{d}/{f}"):
            if l.startswith("JSON_RESULT:"): return json.loads(l[12:])
    except Exception: pass
    return None
json.dump({"arm":arm,"kv":kv,"hc":grab("hc.log"),"lc":grab("lc.log")},open(f"{d}/result.json","w"),indent=1)
PY
  log "ARM $arm DONE"
}

mkdir -p "$R"
log "chain start: $*"
drain_prod
# production goes down with the first stop_all (container name is shared)
for a in "$@"; do run_arm "$a"; done
stop_all
if [ ! -f "$R/NO_RESTORE" ]; then
  log "restore production v12c on :8888"
  for r in 3 2 1 0; do on $r "cd $KIT && ./launch-hermes-v12.sh $r" > "$R/restore-r$r.log" 2>&1 || log "restore launch FAIL rank $r"; done
  t0=$(date +%s); i=0
  while [ $(( $(date +%s) - t0 )) -lt 1800 ]; do
    [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 localhost:8888/v1/models)" = 200 ] && { log "production v12c READY on :8888"; break; }
    i=$((i+1)); if [ $((i % 3)) = 0 ] && [ $i -le 36 ]; then for r in 1 2 3; do on $r "sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true" & done; wait; fi
    sleep 15
  done
fi
log "chain end"
touch "$R/CHAIN_DONE.$(date +%s)"
