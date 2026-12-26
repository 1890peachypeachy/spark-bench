#!/usr/bin/env bash
# Runs ON spark3, detached. One change per arm on loopback 8899. Leaves the last arm serving. ~/ling33/STOP aborts before the next arm.
set -uo pipefail
R=~/ling33; C=ling33-tp4; U=http://127.0.0.1:8899
exec 9>"$R/lock"; flock -n 9 || { echo "another runner holds the lock"; exit 1; }
declare -A H=([1]=spark@10.73.0.1 [2]=spark2@10.73.0.2 [3]=spark4@10.73.0.4)
log(){ echo "$(date '+%F %T') $*" | tee -a "$R/ledger.log"; }
on(){ local r=$1; shift; if [ "$r" = 0 ]; then bash -c "$*"; else ssh -n -o BatchMode=yes -o ConnectTimeout=10 "${H[$r]}" "$*"; fi; }
stop_all(){ for r in 0 1 2 3; do on $r "docker inspect $C >/dev/null 2>&1 && { docker logs $C > ~/ling33-\$(date +%s).log 2>&1; docker stop -t 8 $C; docker rename $C ling33-stopped-\$(date +%s); }; true" >/dev/null & done; wait; sleep 6; }
drain(){ for i in $(seq 90); do n=$(curl -s -m5 $U/metrics | awk '/^vllm:num_requests_(running|waiting)\{/{s+=$2} END{print s+0}'); [ "$n" = 0 ] && return 0; sleep 10; done; log "drain timeout"; return 1; }
for r in 1 2 3; do ssh "${H[$r]}" 'mkdir -p ~/ling33' && rsync -a "$R/kit" "${H[$r]}:ling33/" || { log "kit sync failed rank $r"; exit 1; }; done
for arm in "$@"; do
  [ -f "$R/STOP" ] && { log "STOP file"; break; }
  d=$R/arms/$arm; mkdir -p "$d"; drain || break
  log "ARM $arm stop+launch"; stop_all; bad=0
  for r in 1 2 3 0; do on $r "bash ~/ling33/kit/launch-exp.sh $r $arm" > "$d/launch-r$r.log" 2>&1 || { log "ARM $arm LAUNCH FAIL rank $r: $(tail -2 $d/launch-r$r.log | tr '\n' ' ')"; bad=1; break; }; done
  t0=$(date +%s); ok=0
  while [ $bad = 0 ] && [ $(($(date +%s)-t0)) -lt 1800 ]; do
    curl -fs -m5 $U/v1/models >/dev/null && { ok=1; break; }
    for r in 0 1 2 3; do on $r "docker inspect $C --format '{{.State.Running}}'" | grep -q true || { log "ARM $arm rank $r exited"; bad=1; break; }; done
    sleep 10
  done
  for r in 0 1 2 3; do on $r "docker logs $C 2>&1" > "$d/boot-r$r.log" 2>&1; done
  if [ $ok != 1 ]; then log "ARM $arm BOOT FAIL: $(grep -hE '(Error|error):' $d/boot-r*.log | tail -2 | cut -c1-400 | tr '\n' ' ')"; stop_all; continue; fi
  log "ARM $arm READY $(($(date +%s)-t0))s $(grep -ohE 'GPU KV cache size: [0-9,]+' $d/boot-r0.log | tail -1)"
  python3 -u $R/hc_bench.py $U warm Ling-3.3-flash > $d/hc-warm.log 2>&1
  curl -s $U/metrics | grep spec_decode > $d/spec-before.txt
  python3 -u $R/hc_bench.py $U $arm Ling-3.3-flash > $d/hc.log 2>&1; log "ARM $arm $(grep -v JSON $d/hc.log | tr '\n' ' ' | cut -c1-900)"
  if grep -qE 'CTX=(131072|262144)' $R/kit/exp/$arm.env; then python3 -u $R/lc_bench.py $U $arm Ling-3.3-flash > $d/lc.log 2>&1; log "ARM $arm lc rc=$?"; fi
  curl -s $U/metrics | grep spec_decode > $d/spec-after.txt
  log "ARM $arm DONE"
done
log "chain end"
