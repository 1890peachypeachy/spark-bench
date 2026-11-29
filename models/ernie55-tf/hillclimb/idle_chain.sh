#!/usr/bin/env bash
# Experiment chain for the ERNIE lane on spark3.
#  - Experiments serve on an isolated port (launch_exp.sh: 127.0.0.1:8899), so live agents cannot reach or
#    contaminate them; production :8888 is down while the chain runs (one ERNIE copy fits the Sparks) and the agents'
#    configs fall back to their fallback_model.
#  - Before taking the lane it waits until production has served NO request for IDLE_MIN minutes (request counter
#    frozen, nothing running), then launch_exp.sh waits for no request in flight, so no live request is ever cut off.
#    Later arms need no wait (IDLE_NEXT, default 0: production is already down).
#  - A run is retried once if its phase request counts do not match (CONTAMINATED); with the isolated port that
#    means something else is wrong, so it is logged loudly.
#  - When the list is done (or on STOP), restores the recipe's production launcher on :8888.
# Usage: idle_chain.sh exp1 exp2 ...   env: IDLE_MIN (default 2)  IDLE_NEXT (default 0)
#        PROFILE_EXPS (names run with prof_run.sh)  FIXVAL_EXPS (names run with fixval.sh; pass = "VERDICT: ALL PASS")
set -uo pipefail
HC=/var/tmp/ernie55/hillclimb/tf
LOG=$HC/logs/idle_chain.log
IDLE_MIN=${IDLE_MIN:-2}
PROD_URL=${PROD_URL:-http://127.0.0.1:8888}
export EXP_URL=${EXP_URL:-http://127.0.0.1:${EXP_PORT:-8899}}
metric() { curl -s --max-time 3 "$1/metrics" | awk -v k="$2" '$1==k{print $2}'; }   # url, metric name
count() { local c; c=$(metric "$1" tensorfold:request_latency_seconds_count); echo "${c%.*}"; }
say() { echo "$(date -Is) $*" | tee -a $LOG; }

wait_idle() { # $1 minutes of no production traffic (production down counts as idle); 1 when the STOP file appears
  local need=$(( $1 * 60 )) quiet=0 last=""
  while true; do
    # checked first: with no wait between arms (need 0) the idle test below returns at once
    [ -f $HC/STOP ] && { say "STOP file present"; return 1; }
    local c r; c=$(count "$PROD_URL"); r=$(metric "$PROD_URL" tensorfold:requests_running); r=${r%.*}
    if [ -z "$c" ]; then quiet=$((quiet + 30)); # server down: counts as idle
    elif [ "$c" = "$last" ] && [ "${r:-0}" = 0 ]; then quiet=$((quiet + 30)); else quiet=0; fi
    last=$c
    [ $quiet -ge $need ] && return 0
    sleep 30
  done
}

run_one() { # name -> 0 clean, 2 contaminated, 1 failed
  local name=$1 c1 exp_n
  if [[ " ${PROFILE_EXPS:-} " == *" $name "* ]]; then
    bash $HC/prof_run.sh "$name" > $HC/logs/$name.tmux.log 2>&1 || return 1
    grep -q "LAUNCH_FAILED" $HC/logs/$name.tmux.log && return 1
    exp_n=$(grep -E '^EXP_N=' $HC/exps/$name.env | cut -d= -f2)
    exp_n=${exp_n:-8}      # prof_drive.py: warm 1 + dec1 2 + dec4 4 + pre16k 1
    c1=$(count "$EXP_URL")
    r1=$(metric "$EXP_URL" tensorfold:requests_running); r1=${r1%.*}
    # the launch restarts the server (counter resets to 0), so the post-run count IS the run's own request count
    if [ -n "$c1" ] && { [ "$c1" -gt "$exp_n" ] || [ "${r1:-0}" != 0 ]; }; then say "$name CONTAMINATED: $c1 requests (expected $exp_n), $r1 running"; return 2; fi
    say "$name clean: $c1 requests"; return 0
  fi
  if [[ " ${FIXVAL_EXPS:-} " == *" $name "* ]]; then
    bash $HC/fixval.sh "$name" > $HC/logs/$name.tmux.log 2>&1
    grep -q "LAUNCH_FAILED" $HC/logs/$name.tmux.log && return 1
    say "$name fixval: $(grep -E '^(FAIL |VERDICT)' $HC/logs/$name.fixval.log | tr '\n' ';' | cut -c1-300)"
    grep -q "VERDICT: ALL PASS" $HC/logs/$name.fixval.log && return 0 || return 1
  fi
  bash $HC/run_exp.sh "$name" > $HC/logs/$name.tmux.log 2>&1 || return 1
  grep -q "LAUNCH_FAILED" $HC/logs/$name.tmux.log && return 1
  # run_exp.sh checks every phase's own request count against the server's and writes results/<name>/contaminated
  if [ -f $HC/results/$name/contaminated ]; then say "$name CONTAMINATED (isolated port: investigate): $(head -1 $HC/results/$name/contaminated)"; return 2; fi
  say "$name clean"; return 0
}

say "chain start: $* (isolated experiments at $EXP_URL; production idle window ${IDLE_MIN} min, ${IDLE_NEXT:-0} min between arms)"
need=$IDLE_MIN
for name in "$@"; do
  for try in 1 2; do
    wait_idle "$need" || { say "aborted before $name"; break 2; }
    say "running $name (try $try)"
    run_one "$name"; rc=$?
    need=${IDLE_NEXT:-0}
    [ $rc = 0 ] && break
    [ $rc = 1 ] && { say "$name FAILED"; break; }
    mv $HC/results/$name $HC/results/$name.contaminated.$try 2>/dev/null || true
  done
done
rm -f $HC/STOP   # STOP ends the experiments; production is always restored
wait_idle 1 || true
say "restoring production (recipe launcher)"
bash /var/tmp/ernie55/start_tensorfold.sh >> $LOG 2>&1
/usr/local/bin/nsys shutdown --session=tfprof >/dev/null 2>&1 || true
say "chain done; production restored"
