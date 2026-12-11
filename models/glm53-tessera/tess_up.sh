#!/usr/bin/env bash
# Start one Tessera 0.7.0 rank for GLM-5.3 exlr8 v1.0 + kfly + vision. Usage: tess_up.sh <rank> [profile]
# Flags = kindlingai/recipes glm-5.3/dgx-spark/4x/exlr8-tessera recipe.toml (a1d1831/e978420), weights -> local v1.0+kfly view.
set -u
RANK=$1; PROFILE=${2:-bit387}
M=${M:-/var/tmp/models/glm-5.3-exlr8-v1.0-kfly}
V=$(ls -d /var/tmp/models/glm-5.3-vision-*)
PEERS=10.73.0.3:29500,10.73.0.1:29500,10.73.0.2:29500,10.73.0.4:29500
CTX=${CTX:-163840}; KV=${KV:-$CTX}; PORT=${PORT:-8100}; SLOTS=${SLOTS:-8}
mkdir -p /var/tmp/tessera-kcache
pkill -9 -x tesserax 2>/dev/null; sleep 1
ARGS=(--model "$M" serve --manifest "$PROFILE" --moe tp --sums arx --sum-wire fp8 --kv-dtype fp8
  --max-model-len "$CTX" --kv-cache-tokens "$KV" --slots "$SLOTS" --max-batch-rows 8192 --reuse-prefix
  --sampling-defaults model ${DRAFT---draft auto} --vision-path "$V"
  --shape fast_mla_attend:fp8_q=1 --shape fast_mla_attend_64:fp8_q=1,rows=64..16384
  --shape trellis_turned:mx8_f16=1,rows=64..16384 --shape trellis_mma:mx8_f16=1,rows=64..16384
  --shape picked_trellis_moe_prefill:mx8_f16=1
  --served-model-name GLM-5.3-Flash-EXL3
  --kernel-cache /var/tmp/tessera-kcache --verbs rocep1s0f1,roceP2p1s0f1 --peers "$PEERS" --rank "$RANK")
[ "$RANK" = 0 ] && ARGS+=(--host 0.0.0.0 --port "$PORT")
ARGS+=(${EXTRA:-})
echo "[$(date -Is)] rank $RANK: tesserax ${ARGS[*]}" > /tmp/tess-rank$RANK.log
nohup bash -c 'echo 900 > /proc/self/oom_score_adj; exec "$@"' _ /var/tmp/tessera-0.7.0/tesserax "${ARGS[@]}" >> /tmp/tess-rank$RANK.log 2>&1 < /dev/null &
echo "rank $RANK pid $!"
