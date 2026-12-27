#!/usr/bin/env bash
set -uo pipefail
R=~/ling33; C=ling33-tp4; U=http://127.0.0.1:8899
LOG="$R/probe27/run.log"
exec 9>"$R/lock"; flock -n 9 || { echo "another runner holds the lock"; exit 1; }
declare -A H=([1]=spark@10.73.0.1 [2]=spark2@10.73.0.2 [3]=spark4@10.73.0.4)
log(){ echo "$(date '+%F %T') $*" | tee -a "$LOG" "$R/ledger.log"; }
on(){ local r=$1; shift; if [ "$r" = 0 ]; then bash -c "$*"; else ssh -n -o BatchMode=yes -o ConnectTimeout=10 "${H[$r]}" "$*"; fi; }
stop_all(){ for r in 0 1 2 3; do on $r "docker inspect $C >/dev/null 2>&1 && { docker logs $C > ~/ling33-\$(date +%s).log 2>&1; docker stop -t 8 $C; docker rename $C ling33-stopped-\$(date +%s); }; true" >/dev/null & done; wait; sleep 6; }

launch_arm(){
  local arm=$1
  local d=$R/probe27/$arm
  mkdir -p "$d"
  log "ARM $arm stop+launch"
  stop_all
  local bad=0
  for r in 1 2 3 0; do
    on $r "bash ~/ling33/kit/launch-exp.sh $r $arm" > "$d/launch-r$r.log" 2>&1 || {
      log "ARM $arm LAUNCH FAIL rank $r: $(tail -3 "$d/launch-r$r.log" | tr '\n' ' ')"
      bad=1; break
    }
  done
  local t0=$(date +%s) ok=0
  while [ $bad = 0 ] && [ $(($(date +%s)-t0)) -lt 1500 ]; do
    curl -fs -m5 $U/v1/models >/dev/null && { ok=1; break; }
    for r in 0 1 2 3; do
      on $r "docker inspect $C --format '{{.State.Running}}'" | grep -q true || {
        log "ARM $arm rank $r exited"
        bad=1; break
      }
    done
    sleep 10
  done
  for r in 0 1 2 3; do on $r "docker logs $C 2>&1" > "$d/boot-r$r.log" 2>&1; done
  if [ $ok != 1 ]; then
    log "ARM $arm BOOT FAIL: $(grep -hE '(Error|error|Exception|Traceback):' "$d"/boot-r*.log | tail -3 | cut -c1-400 | tr '\n' ' ')"
    stop_all
    LAST_UP=""
    return 1
  fi
  local kv=$(grep -ohE 'GPU KV cache size: [0-9,]+' "$d/boot-r0.log" | tail -1)
  log "ARM $arm READY $(($(date +%s)-t0))s $kv"
  LAST_UP="$arm"
  return 0
}
set -e
cd "$R/probe27"
base=d26k5_il5_opt1
cache=/var/tmp/ling33-cache/probe27
for r in 0 1 2 3; do
  on "$r" "docker inspect -f '{{index .Config.Labels \"arm\"}}' $C | grep -Fx $base && test ! -e $cache && mkdir $cache"
done
mkdir raw
idle(){
  curl -fsS -m5 "$U/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/ {n++;s+=$NF} END {exit !(n==2 && s==0)}'
}
log 'waiting for idle lane'
for i in {1..360}; do
  if idle && sleep 10 && idle; then break; fi
  sleep 10
done
idle
systemctl --user stop ling33-alias
trap 'systemctl --user start ling33-alias' EXIT
sleep 3
idle
restore(){
  trap - EXIT
  log "Restoring $base"
  launch_arm "$base" || { log "RESTORE FAILED"; exit 1; }
  curl -fsS -m30 "$U/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"Ling-3.3-flash","messages":[{"role":"user","content":"Say OK"}],"max_tokens":8}' > smoke.json
  systemctl --user start ling33-alias
  systemctl --user is-active ling33-alias
  log "RESTORED $base"
}
trap restore EXIT
bench(){
  local arm=$1 d=$R/probe27/$1
  launch_arm "$arm" || return 1
  export PYTHONPATH=$R
  timeout 300 python3 "$R/day26/hc26.py" "$U" warm Ling-3.3-flash > "$d/warm.log" || return 1
  curl -fsS "$U/metrics" | grep spec_decode > "$d/spec-before.txt" || return 1
  timeout 180 python3 "$R/day26/quality_check.py" --base-url "$U/v1" --model Ling-3.3-flash --tag "$arm" --out "$d/qc.json" > "$d/qc.log" || return 1
  grep -E 'QUALITY: (15|16)/16' "$d/qc.log" || return 1
  timeout 900 python3 -u "$R/day26/hc26.py" "$U" "$arm" Ling-3.3-flash > "$d/hc.log" || return 1
  curl -fsS "$U/metrics" | grep spec_decode > "$d/spec-after.txt"
  grep -E 'C1 mean|PF16K|GATES' "$d/hc.log"
  grep -q 'math=True.*tool=True' "$d/hc.log" || return 1
  timeout 900 python3 -u "$R/day26/lc26.py" "$U" "$arm" Ling-3.3-flash > "$d/lc.log"
}
bench batch27 || log 'control failed'
launch_arm calib27 || exit 1
timeout 900 python3 calibrate_w4a4_scales.py drive --num-prompts 64 > drive.log
cp "$cache"/rank0.layer*.pt raw/
for r in 1 2 3; do
  scp -q "${H[$r]}:$cache/rank$r.layer*.pt" raw/
done
docker run --rm --network none --memory=2g --user "$(id -u):$(id -g)" -v "$PWD:/probe" --entrypoint python3 ling33-sparknet:v1 /probe/calibrate_w4a4_scales.py merge --nodes local,local,local,local --remote-dir /probe/raw --staging-dir /probe/staging --out /probe/input_scales.pt > merge.log
cp input_scales.pt "$cache/"
for r in 1 2 3; do
  scp -q input_scales.pt "${H[$r]}:$cache/"
  on "$r" "cd $cache && echo $(sha256sum input_scales.pt) | sha256sum -c -"
done
bench b12x27 || exit 1
