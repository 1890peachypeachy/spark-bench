#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CONF="${1:-$HERE/env.conf}"
source "$CONF"

# Stop any prior containers first
bash "$HERE/stop.sh" "$CONF"

# Ensure cache dirs & compact memory on all 4 Sparks
for h in "${HOSTS[@]}"; do
  ssh -o BatchMode=yes "$h" "mkdir -p ${CACHE_ROOT}/{fi,triton,vllm,inductor,nv,hf,tilelang}; sudo -n /usr/local/sbin/spark-compact-mem.sh >/dev/null 2>&1 || true" &
done
wait

# Build common vllm args
VLLM_ARGS=(
  serve /model
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --dtype bfloat16
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --reasoning-parser ernie5
  --tool-call-parser ernie5
  --enable-auto-tool-choice
  --disable-custom-all-reduce
  --host "$HOST_BIND"
  --port "$PORT"
)

if [[ -n "${KV_CACHE_MEMORY_BYTES:-}" ]]; then
  VLLM_ARGS+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
fi
if [[ -n "${BLOCK_SIZE:-}" ]]; then
  VLLM_ARGS+=(--block-size "$BLOCK_SIZE")
fi
if [[ "${ENABLE_PREFIX_CACHING:-1}" == "1" ]]; then
  VLLM_ARGS+=(--enable-prefix-caching)
fi
if [[ "${MOE_BACKEND:-auto}" != "auto" ]]; then
  VLLM_ARGS+=(--moe-backend "$MOE_BACKEND")
fi
if [[ "${LOAD_FORMAT:-auto}" != "auto" ]]; then
  VLLM_ARGS+=(--load-format "$LOAD_FORMAT")
fi
if [[ "${ENABLE_FLASHINDEXER:-0}" == "1" ]]; then
  VLLM_ARGS+=(--hf-overrides '{"enable_flashindexer":true}')
fi
if [[ "${DSPARK_TOKENS:-0}" != "0" ]]; then
  VLLM_ARGS+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK_TOKENS},\"draft_sample_method\":\"${DSPARK_SAMPLE_METHOD:-probabilistic}\"}")
fi
if [[ -n "${COMPILATION_CONFIG:-}" ]]; then
  VLLM_ARGS+=(--compilation-config "$COMPILATION_CONFIG")
fi
if [[ -n "${CUDAGRAPH_CAPTURE_SIZES:-}" ]]; then
  read -r -a _CG_SIZES <<< "$CUDAGRAPH_CAPTURE_SIZES"
  VLLM_ARGS+=(--cudagraph-capture-sizes "${_CG_SIZES[@]}")
fi

# Launch ranks 3, 2, 1, 0
for r in 3 2 1 0; do
  h="${HOSTS[$r]}"
  ip="${IPS[$r]}"
  RANK_ARGS=()
  case "$PARALLEL_MODE" in
    tp4)
      RANK_ARGS+=(--tensor-parallel-size 4 --nnodes 4 --node-rank "$r" --master-addr "${IPS[0]}" --master-port "$MASTER_PORT" --distributed-executor-backend mp)
      [[ "$r" != "0" ]] && RANK_ARGS+=(--headless)
      ;;
    tp4_ep4)
      RANK_ARGS+=(--tensor-parallel-size 4 --enable-expert-parallel --nnodes 4 --node-rank "$r" --master-addr "${IPS[0]}" --master-port "$MASTER_PORT" --distributed-executor-backend mp)
      [[ "$r" != "0" ]] && RANK_ARGS+=(--headless)
      ;;
    dp4_ep4)
      RANK_ARGS+=(--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-start-rank "$r" --data-parallel-address "${IPS[0]}" --data-parallel-rpc-port "$DP_RPC_PORT" --enable-expert-parallel)
      [[ "$r" != "0" ]] && RANK_ARGS+=(--headless)
      ;;
    *)
      echo "Unknown PARALLEL_MODE=$PARALLEL_MODE" >&2; exit 2
      ;;
  esac

  CMD_STR=""
  for a in "${VLLM_ARGS[@]}" "${RANK_ARGS[@]}"; do
    CMD_STR+=" $(printf %q "$a")"
  done
  [[ -n "${EXTRA_VLLM_ARGS:-}" ]] && CMD_STR+=" ${EXTRA_VLLM_ARGS}"

  NCCL_EXTRA=""
  [[ -n "${NCCL_ALGO:-}" ]] && NCCL_EXTRA+=" -e NCCL_ALGO=${NCCL_ALGO}"
  [[ -n "${NCCL_MIN_NCHANNELS:-}" ]] && NCCL_EXTRA+=" -e NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS}"
  [[ -n "${NCCL_MAX_NCHANNELS:-}" ]] && NCCL_EXTRA+=" -e NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS}"
  [[ "${NCCL_IB_QPS_PER_CONNECTION:-1}" != "1" ]] && NCCL_EXTRA+=" -e NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION}"
  [[ "${NCCL_IB_SPLIT_DATA_ON_QPS:-0}" != "0" ]] && NCCL_EXTRA+=" -e NCCL_IB_SPLIT_DATA_ON_QPS=${NCCL_IB_SPLIT_DATA_ON_QPS}"

  ssh -o BatchMode=yes "$h" "docker run -d --restart no --name ${CTN} --gpus all --network host --ipc host \
    --oom-score-adj 1000 --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
    --memory 106g --memory-swap 106g --entrypoint vllm \
    -v ${MODEL_DIR}:/model:ro -v ${CACHE_ROOT}:/cache \
    -e VLLM_HOST_IP=${ip} -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH} \
    -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0} \
    -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-256} \
    -e DG_JIT_USE_NVRTC=${DG_JIT_USE_NVRTC} \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
    -e FLASHINFER_WORKSPACE_BASE=/cache/fi -e TRITON_CACHE_DIR=/cache/triton -e VLLM_CACHE_ROOT=/cache/vllm \
    -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e CUDA_CACHE_PATH=/cache/nv -e HF_HOME=/cache/hf \
    -e TILELANG_CACHE_DIR=/cache/tilelang -e XDG_CACHE_HOME=/cache \
    -e GLOO_SOCKET_IFNAME=${FABRIC_IFACE} -e NCCL_SOCKET_IFNAME=${FABRIC_IFACE} \
    -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=${NCCL_IB_HCA} -e NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX} \
    -e NCCL_IB_TC=${NCCL_IB_TC} -e NCCL_IB_MERGE_NICS=${NCCL_IB_MERGE_NICS} -e NCCL_CROSS_NIC=${NCCL_CROSS_NIC} \
    -e NCCL_IB_SUBNET_AWARE_ROUTING=${NCCL_IB_SUBNET_AWARE_ROUTING} -e NCCL_IB_SUBNET_PREFIX_LEN=${NCCL_IB_SUBNET_PREFIX_LEN} \
    -e NCCL_CUMEM_ENABLE=1 -e NCCL_RUNTIME_CONNECT=1 -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 \
    -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=${NCCL_DEBUG} \
    ${NCCL_EXTRA} ${EXTRA_DOCKER_ENV:-} \
    ${IMAGE} ${CMD_STR}" >/dev/null
  echo "Launched rank ${r} on ${h} (${ip})"
done

# Wait for /health == 200 on rank 0 (up to 900s for cold JIT)
t0=$SECONDS
while (( SECONDS - t0 < 900 )); do
  code=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${HOSTS[0]}" "curl -s -m 3 -o /dev/null -w %{http_code} http://127.0.0.1:${PORT}/health || true" 2>/dev/null || true)
  if [[ "$code" == "200" ]]; then
    echo "READY after $((SECONDS - t0))s on ${HOSTS[0]}:${PORT}"
    bash "$HERE/status.sh" "$CONF"
    exit 0
  fi
  for r in 0 1 2 3; do
    st=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${HOSTS[$r]}" "docker inspect -f {{.State.Running}} ${CTN} 2>/dev/null || echo false" 2>/dev/null || echo "true")
    if [[ "$st" != "true" ]]; then
      echo "ERROR: rank ${r} (${HOSTS[$r]}) exited after $((SECONDS - t0))s! Tail logs:" >&2
      ssh -o BatchMode=yes "${HOSTS[$r]}" "docker logs --tail 60 ${CTN} 2>&1" >&2
      exit 1
    fi
  done
  sleep 5
done
echo "TIMEOUT waiting for ${CTN} after 900s" >&2
ssh -o BatchMode=yes "${HOSTS[0]}" "docker logs --tail 60 ${CTN} 2>&1" >&2
exit 1
