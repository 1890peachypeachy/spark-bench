#!/usr/bin/env bash
# Runs ON THE HEAD (spark3). One grid cell = boot vLLM (TP4 over Ray, fabric) -> speed probe -> halluc_eval -> qbench -> LiveCodeBench -> teardown.
# usage: cell.sh <depth> <omega> <tag> <suite> [--no-lcb]
set -uo pipefail
D="$1"; OM="$2"; TAG="$3"; SUITE="$4"; NOLCB="${5:-}"
BASE=/var/tmp/dsv41-loop; KIT=$BASE/kit
MODEL=/var/tmp/models/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
CKPT_DIR=$KIT/adapters/r5a-000300
ARM="fullres_r5a-000300_${TAG}"
OUT=$BASE/results/$ARM; mkdir -p "$OUT"
PORT=8000; TP=4; MAX_TOKENS=${MAX_TOKENS:-32768}
log(){ echo "$(date '+%F %T') [cell:$TAG] $*" | tee -a "$OUT/cell.log"; }

export PATH=$KIT/.venv/bin:/usr/local/cuda/bin:$HOME/.local/bin:$PATH
export CUDA_HOME=/usr/local/cuda CUDA_PATH=/usr/local/cuda
export LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/sbsa-linux/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}
# FLEET: fabric pinning + offline (no HF fetches; weights are local)
export NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1 TP_SOCKET_IFNAME=enp1s0f1np1
export NCCL_IB_HCA=rocep1s0f1 NCCL_IB_GID_INDEX=3 NCCL_IB_ADDR_RANGE=10.73.0.0/24 HF_HUB_OFFLINE=1
export C_INCLUDE_PATH=$BASE/pyinc/python3.12:$BASE/pyinc TRITON_CACHE_DIR=$BASE/cache/triton TORCH_EXTENSIONS_DIR=$BASE/cache/torch_ext TORCHINDUCTOR_CACHE_DIR=$BASE/cache/inductor FLASHINFER_WORKSPACE_BASE=$BASE/cache/flashinfer MAX_JOBS=2 VLLM_CACHE_ROOT=$BASE/cache/vllm XDG_CACHE_HOME=$BASE/cache/xdg TORCH_HOME=$BASE/cache/torch

ray status >/dev/null 2>&1 || { log "FATAL: no Ray cluster (run: dsv41loop.sh ray-up)"; exit 3; }
NGPU=$(ray status 2>/dev/null | awk '/GPU/ {split($1,a,"/"); print int(a[2]); exit}')
[ "${NGPU:-0}" -ge 4 ] || { log "FATAL: ray sees ${NGPU:-0} GPUs, need 4"; exit 3; }

# Unified-memory Spark profile with disk_offload patch
ENGRAM_CFG='{"disk_offload":true}'; GPU_UTIL=0.75; MAX_SEQS=12; MAX_BTOK=2048
if [ "$SUITE" = "smoke4" ] || [ "$SUITE" = "fast4" ]; then CONC=4; else CONC=12; fi
LM_ONLY=(); vllm serve --help=MultiModalConfig 2>&1 | grep -q -- '--language-model-only' && LM_ONLY=(--language-model-only)

log "boot: depth=$D omega=$OM engram=$ENGRAM_CFG util=$GPU_UTIL seqs=$MAX_SEQS btok=$MAX_BTOK conc=$CONC vllm=$(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null | tail -1)"
env \
  VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_RUST_FRONTEND=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="DSV41_LOOP_,DSV41_ENGRAM_,CUDA_,NCCL_,GLOO_,TP_,PYTORCH_,TORCH_,TRITON_,TORCHINDUCTOR_,FLASHINFER_,HF_" \
  VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="DSV41_LOOP_DIR,DSV41_LOOP_DEPTH,DSV41_LOOP_ZERO,DSV41_LOOP_CD_OMEGA,DSV41_LOOP_CD_REF,DSV41_LOOP_ANCHOR_ONLY,DSV41_ENGRAM_DISK,DSV41_ENGRAM_DISK_THREADS,DSV41_ENGRAM_DISK_CHUNK,C_INCLUDE_PATH,TRITON_CACHE_DIR,TORCH_EXTENSIONS_DIR,TORCHINDUCTOR_CACHE_DIR,FLASHINFER_WORKSPACE_BASE,VLLM_CACHE_ROOT,XDG_CACHE_HOME,TORCH_HOME,MAX_JOBS,CUDA_HOME,CUDA_PATH,LIBRARY_PATH,LD_LIBRARY_PATH,PATH" \
  DSV41_ENGRAM_DISK=1 DSV41_ENGRAM_DISK_THREADS=32 DSV41_ENGRAM_DISK_CHUNK=16 \
  DSV41_LOOP_DIR="$CKPT_DIR" DSV41_LOOP_DEPTH="$D" DSV41_LOOP_ZERO=0 DSV41_LOOP_CD_OMEGA="$OM" DSV41_LOOP_CD_REF=prev \
  vllm serve "$MODEL" --served-model-name deepseek-v41-flash-1017 --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size "$TP" --distributed-executor-backend ray "${LM_ONLY[@]}" \
    --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --kv-cache-dtype fp8_ds_mla \
    --engram-config "$ENGRAM_CFG" --max-model-len 36864 --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$MAX_BTOK" \
    --gpu-memory-utilization "$GPU_UTIL" --enforce-eager --no-swa-bounded-replay --trust-remote-code \
  > "$OUT/vllm.log" 2>&1 &
SPID=$!
cleanup(){ kill -TERM $SPID 2>/dev/null; for _ in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; kill -KILL $SPID 2>/dev/null; }
trap cleanup EXIT INT TERM

up=0; T0=$(date +%s)
for _ in $(seq 1 1800); do
  kill -0 $SPID 2>/dev/null || break
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { up=1; break; }
  sleep 2
done
BOOT_S=$(( $(date +%s) - T0 ))
if [ "$up" != 1 ]; then log "FAIL: server did not come up (boot ${BOOT_S}s). tail:"; tail -n 60 "$OUT/vllm.log" | tee -a "$OUT/cell.log"; exit 1; fi
log "server healthy after ${BOOT_S}s"
echo "{\"boot_s\": $BOOT_S}" > "$OUT/boot.json"

count_ray_logs() {
  python3 -c 'import re,sys; pat=sys.argv[1]; tot=0
for ln in open(sys.argv[2], errors="ignore"):
  if pat in ln:
    m=re.search(r"\[repeated (\d+)x", ln)
    tot += 1 + (int(m.group(1)) if m else 0)
print(tot)' "$1" "$2"
}
en_disk=$(count_ray_logs "Engram table DISK-backed:" "$OUT/vllm.log")
en_pinned=$(count_ray_logs "Engram table offloaded to pinned host memory" "$OUT/vllm.log")
log "engram disk-backed count=$en_disk pinned_count=$en_pinned (expected >= 8 disk, 0 pinned)"
grep "Engram table DISK-backed:" "$OUT/vllm.log" | tee -a "$OUT/cell.log" || true
if [ "${en_disk:-0}" -lt 8 ] || [ "${en_pinned:-0}" -gt 0 ]; then
  log "FATAL: expected >= 8 Engram disk-backed and 0 pinned, got disk=$en_disk pinned=$en_pinned"
  exit 7
fi

if [ "$D" -gt 1 ]; then
  n=$(count_ray_logs "dsv41_loop: bound weights on tp_rank=" "$OUT/vllm.log")
  [ "${n:-0}" -ge "$TP" ] || { log "FATAL: only $n/$TP ranks bound dsv41_loop (silent stock fallback!)"; grep dsv41_loop "$OUT/vllm.log" | tail -5; exit 6; }
  log "verified $n/$TP ranks bound dsv41_loop"
fi

log "speed probe"
python "$KIT/fleet/speed_probe.py" --server "http://127.0.0.1:$PORT" --model deepseek-v41-flash-1017 --out "$OUT/speed.json" 2>&1 | tee -a "$OUT/cell.log"

log "halluc_eval think=off"
python "$KIT/fleet/halluc_eval.py" --server "http://127.0.0.1:$PORT" --model deepseek-v41-flash-1017 --think off --summary-fixture "$KIT/fleet/qbench/inputs/summary.json" --out "$OUT/halluc_off.json" 2>&1 | tee -a "$OUT/cell.log"

log "halluc_eval think=on"
python "$KIT/fleet/halluc_eval.py" --server "http://127.0.0.1:$PORT" --model deepseek-v41-flash-1017 --think on --summary-fixture "$KIT/fleet/qbench/inputs/summary.json" --out "$OUT/halluc_on.json" 2>&1 | tee -a "$OUT/cell.log"

log "qbench math,summary,if (think=off)"
python "$KIT/fleet/qbench/qbench.py" --base-url "http://127.0.0.1:$PORT/v1" --model deepseek-v41-flash-1017 --api-key EMPTY --areas math,summary,if --workers 4 --out "$OUT/qbench.json" 2>&1 | tee -a "$OUT/cell.log"

if [ "$NOLCB" != "--no-lcb" ]; then
  docker inspect -f '{{.State.Running}}' lcb-sandbox 2>/dev/null | grep -q true || { log "FATAL: lcb-sandbox container not running (dsv41loop.sh sandbox-up)"; exit 5; }
  export TMPDIR=$BASE/sbx LCB_DOCKER_SANDBOX=lcb-sandbox
  log "LCB suite=$SUITE concurrency=$CONC max_tokens=$MAX_TOKENS"
  T1=$(date +%s)
  python "$KIT/bench_data/lcb_eval.py" --server "http://127.0.0.1:$PORT" --problems "$KIT/bench_data/problems_lcb60_plus.jsonl" \
    --ids "$KIT/bench_data/${SUITE}.txt" --arm "$ARM" --effort high --max-tokens "$MAX_TOKENS" --concurrency "$CONC" \
    --request-timeout 10800 --retries 2 --out "$OUT" 2>&1 | tee -a "$OUT/lcb.log" | tail -n 40
  rc=${PIPESTATUS[0]}
  if [ "$rc" = 3 ]; then
    log "retrying incomplete items"
    python "$KIT/bench_data/lcb_eval.py" --server "http://127.0.0.1:$PORT" --problems "$KIT/bench_data/problems_lcb60_plus.jsonl" \
      --ids "$KIT/bench_data/${SUITE}.txt" --arm "$ARM" --effort high --max-tokens "$MAX_TOKENS" --concurrency "$CONC" \
      --request-timeout 10800 --retries 2 --out "$OUT" 2>&1 | tee -a "$OUT/lcb.log" | tail -n 20
  fi
  echo "{\"batch_wall_s\": $(( $(date +%s) - T1 )), \"suite\": \"$SUITE\"}" > "$OUT/batch_meta.json"
fi
log "CELL DONE"
SHEOF'