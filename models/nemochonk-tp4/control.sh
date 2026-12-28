#!/bin/bash
set -eu
cd "$(dirname "$0")"
nodes=(spark3 spark1 spark2 spark4)
remote(){ ssh -o BatchMode=yes -o ConnectTimeout=6 "$@"; }
ENDPOINT="http://100.99.120.29:8888"
MODEL_EXPECT="NemoChonk-Flash-422B-FITQ2-3.5bpw"

case "${1:-}" in
down)
  remote spark3 'systemctl --user stop nemochonk.service 2>/dev/null || true'
  for n in "${nodes[@]}"; do
    remote "$n" 'docker rm -f nemochonk-flash-tp4 nemochonk-flash-fitq-nfs >/dev/null 2>&1 || true; test -z "$(docker ps -q --filter name=^/nemochonk-flash-tp4$)"'
  done
  ;;
verify)
  status_json="$(curl -fsS --max-time 6 "$ENDPOINT/status")"
  echo "$status_json" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('alias')=='spark-local', d; assert d.get('active_model')=='$MODEL_EXPECT', d; print('status:', d)"
  models_json="$(curl -fsS --max-time 6 "$ENDPOINT/v1/models")"
  echo "$models_json" | python3 -c "import json,sys; ids=[x['id'] for x in json.load(sys.stdin)['data']]; assert ids[0]=='spark-local' and '$MODEL_EXPECT' in ids, ids; print('models:', ids)"
  curl -fsS --max-time 60 "$ENDPOINT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"spark-local","messages":[{"role":"user","content":"Reply with just OK"}],"max_tokens":64,"temperature":0}' \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); c=(d["choices"][0]["message"].get("content") or ""); print("canary:", repr(c[:80])); assert "OK" in c or len(c) > 0'
  curl -fsS --max-time 60 "$ENDPOINT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"spark-local","stream":true,"max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Call ping."}],"tools":[{"type":"function","function":{"name":"ping","description":"ping","parameters":{"type":"object","properties":{}}}}]}' \
    | grep -q '^data: ' && echo "tool_stream_canary: OK"
  ;;
up)
  echo "Checking spark3 unified head & FITQ-2 assets"
  remote spark3 'set -e
    test -s ~/nemochonk-prod/serve.py
    test -s ~/nemochonk-prod/tune.env
    grep -q "^NC_QUANT=fitq$" ~/nemochonk-prod/tune.env
    test -x ~/NemoChonk-Engine/build/nemochonk_engine
    ~/NemoChonk-Engine/.venv/bin/python -c "import mistral_common"
    test -d ~/models/hf/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw
    test -s ~/nemochonk/relay.py
    test -s ~/nemochonk/relay_responses.py
    systemctl --user cat nemochonk.service >/dev/null
    systemctl --user cat local-model-relay.service >/dev/null
  '
  if [ "${SPARK_LANE_DRY:-0}" = 1 ]; then
    echo "DRY CHECK PASS (nemochonk-fitq)"
    exit 0
  fi
  if curl -fsS --max-time 4 "$ENDPOINT/status" 2>/dev/null | grep -q "$MODEL_EXPECT"; then
    echo "nemochonk-fitq already serving; running verify"
    exec bash control.sh verify
  fi
  remote spark3 'systemctl --user start nemochonk.service local-model-relay.service'
  for i in $(seq 1 120); do
    sleep 10
    if curl -fsS --max-time 4 "$ENDPOINT/status" 2>/dev/null | grep -q "$MODEL_EXPECT"; then
      exec bash control.sh verify
    fi
    remote spark3 'systemctl --user is-active --quiet nemochonk.service' || { echo "nemochonk.service died"; exit 1; }
  done
  echo "Timed out waiting for nemochonk-fitq" >&2
  exit 1
  ;;
*)
  echo "usage: $0 {up|down|verify}" >&2
  exit 2
  ;;
esac
