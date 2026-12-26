#!/bin/bash
set -euo pipefail
cd ~/ling33/day26
exec 8>campaign.lock
flock -n 8
test ! -e started
test -f /var/tmp/models/Ling-3.3-flash-dspark-7516999/VERIFIED
test "$(docker inspect ling33-tp4 -f '{{.Config.Labels.arm}}')" = orig5b12x
systemctl --user is-active ling33-alias.service
flock -n ../lock true
test ! -e STOP
idle(){
 curl -fsS --max-time 5 localhost:8899/metrics | awk '/^vllm:num_requests_(running|waiting)\{/{s+=$2;n++} END{exit !(n==2 && s==0)}'
}
smoke(){
 curl -fsS --max-time 60 localhost:8899/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Ling-3.3-flash","messages":[{"role":"user","content":"Return only the product of 17 and 23."}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":20}' | python3 -c 'import json,sys;assert "391" in json.load(sys.stdin)["choices"][0]["message"]["content"]'
}
serve(){
 local arm=$1
 if [[ $(docker inspect ling33-tp4 -f '{{.Config.Labels.arm}}' 2>/dev/null || true) != "$arm" ]] || ! smoke; then
   cp "../kit/exp/$arm.env" "../kit/exp/restore26_$arm.env" || return 1
   bash run26.sh "restore26_$arm" || return 1
   smoke || return 1
 fi
 systemctl --user start ling33-alias.service || return 1
 sleep 2
 systemctl --user is-active ling33-alias.service || return 1
 echo "$arm" > SERVING
 date
}
recover(){
 trap - EXIT INT TERM
 if [[ -e STOP ]];then mv STOP "STOP.$(date +%s)";fi
 echo "restore original"
 serve orig5b12x || echo RESTORE_FAILED
}
for i in {1..720};do
 if idle && sleep 3 && idle;then break;fi
 sleep 5
done
idle
touch started
trap recover EXIT
trap 'exit 1' TERM INT
systemctl --user stop ling33-alias.service
for i in {1..120};do if idle;then break;fi;sleep 5;done
idle
for a in d26k5 d26s32 d26h128 d26h1024;do
 test ! -e STOP
 date; echo "testing $a"
 if bash run26.sh "$a";then
  if [[ "$a" == d26h* ]];then docker logs ling33-tp4 2>&1 | grep LING_HYBRID_DG > "../arms/$a/hybrid.log" || true;fi
 fi
 if [[ $a == d26k5 ]];then test "$(python3 choose26.py d26k5)" = d26k5;fi
done
best=$(python3 choose26.py d26k5 d26s32 d26h128 d26h1024)
echo "selected $best"
serve "$best"
trap - EXIT
echo COMPLETE
