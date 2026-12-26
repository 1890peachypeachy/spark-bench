#!/bin/bash
set -eu
cd "$(dirname "$0")"
nodes=(spark3 spark1 spark2 spark4)
remote(){ ssh -o BatchMode=yes -o ConnectTimeout=6 "$@"; }
case "$1" in
down)
 remote spark3 "systemctl --user stop ling33-alias.service"
 for n in "${nodes[@]}"; do
  remote "$n" 'if docker ps -aq --filter name=^/ling33-tp4$ --filter label=lane=ling33-tp4 | grep -q .; then docker logs ling33-tp4 > ~/ling33-$(date +%s).log 2>&1; docker stop -t 8 ling33-tp4 && docker rename ling33-tp4 ling33-stopped-$(date +%s); fi; test -z "$(docker ps -q --filter name=ling33-tp4)"'
 done;;
verify)
 curl -fsS --max-time 6 http://100.99.120.29:8888/v1/models | grep -q Ling-3.3-flash
 remote spark3 'curl -fsS localhost:8899/v1/models|grep -q Ling-3.3-flash && curl -fsS --max-time 90 localhost:8899/v1/chat/completions -H "Content-Type: application/json" -d '\''{"model":"Ling-3.3-flash","messages":[{"role":"user","content":"Reply only with OK"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":16}'\'' | python3 -c "import json,sys; x=json.load(sys.stdin); print(x[\"choices\"][0][\"message\"][\"content\"]); assert \"OK\" in x[\"choices\"][0][\"message\"][\"content\"]"';;
up)
 for n in "${nodes[@]}"; do
  echo "Checking $n"
  remote "$n" 'set -e; cd /var/tmp/models/ling33-runtime; test -f READY; test -s pinned/vllm/__init__.py; test -s draft.json; test -s ../Ling-3.3-flash-NVFP4-FP8T/config.json; test -f ../Ling-3.3-flash-dspark-7516999/VERIFIED; test -s ../Ling-3.3-flash-dspark-7516999/draft_model.safetensors; docker image inspect ling33-sparknet:v1 >/dev/null; cd ~/ling33/kit; test -s fp8.py; test -s csa1225.py; test -s scheduler_il.py; test -s launch-exp.sh; test -s exp/b12x_262k.env; test -s exp/csa262.env; test -s exp/d26k5.env; test -s exp/d26k5_il5.env; if [ "'"${SPARK_LANE_DRY:-0}"'" = 1 ]; then exit 0; fi; test -z "$(docker ps --format "{{.Names}}"|grep -E "^(ling33-tp4|spark-ds41f)$")"; nvidia-smi --query-compute-apps=pid --format=csv,noheader|grep . && exit 1; test $(free -g|awk "/Mem:/{print \$7}") -ge 110; test -z "$(ss -Htl "sport = :8899 or sport = :29551")"'
 done
 if [ "${SPARK_LANE_DRY:-0}" = 1 ]; then exit 0; fi
 for r in 1 2 3 0; do
  remote "${nodes[$r]}" "bash ~/ling33/kit/launch-exp.sh $r d26k5_il5"
 done
 for i in {1..120}; do
  sleep 10
  if remote spark3 'curl -fs --max-time 3 localhost:8899/v1/models|grep -q Ling-3.3-flash'; then remote spark3 "systemctl --user start ling33-alias.service"; exec bash control.sh verify; fi
  for n in "${nodes[@]}"; do remote "$n" 'docker inspect ling33-tp4 --format "{{.State.Running}}"|grep -q true' || exit 1; done
 done
 exit 1;;
*) exit 2;;
esac
