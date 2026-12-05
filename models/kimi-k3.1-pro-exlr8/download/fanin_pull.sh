#!/bin/bash
# spark1 fan-in pull watcher: waits for each helper's HALF_DONE marker via fabric ssh,
# rsync-pulls its slice into the landing dir, then touches FANIN markers on the helper.
# Writes ~/kimi-dl-k31/FANIN_STATUS.log; final line ALL_FANIN_DONE or notes failures.
LAND=/home/spark/models/Kimi-K3.1-Pro-exlr8-k1p5
MD=/home/spark/kimi-dl-k31
STATUS=$MD/FANIN_STATUS.log
touch "$STATUS"
log(){ echo "$(date -Is) $*" >> "$STATUS"; }

declare -A HOST=( [spark2]=spark2@10.73.0.2 [spark3]=spark3@10.73.0.3 [spark4]=spark4@10.73.0.4 )
FAILURES=0
for n in spark2 spark3 spark4; do
  h=${HOST[$n]}
  # wait for half-done (poll; also watch for fail marker)
  while true; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "test -f ~/kimi-dl-k31/.HALF_DONE_$n" 2>/dev/null; then
      break
    fi
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "test -f ~/kimi-dl-k31/.HALF_FAIL_$n" 2>/dev/null; then
      log "$n HALF_FAIL — slice incomplete, NOT pulling"; FAILURES=1; break
    fi
    sleep 90
  done
  [ "$FAILURES" = "1" ] && continue
  log "$n half done — pulling slice over fabric"
  if rsync -aL --exclude='.HALF_*' --exclude='.cache' "$h:kimi-dl-k31/files/" "$LAND/"; then
    ssh -o BatchMode=yes "$h" "touch ~/kimi-dl-k31/.FANIN_DONE_$n" 2>/dev/null
    log "$n fanin done"
  else
    log "$n RSYNC FAILED"; FAILURES=1
  fi
done
if [ "$FAILURES" = "0" ]; then
  log "ALL_FANIN_DONE"
else
  log "FANIN_COMPLETED_WITH_FAILURES"
fi
