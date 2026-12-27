#!/bin/bash
# Experiment launcher. Same as ../launch.sh when the arm file is empty. Usage: launch-exp.sh RANK ARM
set -euo pipefail
trap 'echo "guard failed at line $LINENO: $BASH_COMMAND"' ERR
here=$(cd "$(dirname "$0")" && pwd)
rank=$1; arm=$2; port=8899
CTX=32768 SEQS=8 BATCH=2048 GMU=0.84 KVD=fp8 SPEC='' IMG=ling33-base:dev845 IMGID='' COMPILE='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
ENVS=() VARGS=() MOUNTS=() DARGS=() DRAFT_CFG=/var/tmp/models/ling33-runtime/draft.json MDIR=Ling-3.3-flash-NVFP4 MOE=marlin
source "$here/exp/$arm.env"
ctx=$CTX
case $rank in 0|1|2|3);; *) exit 2;; esac
case $port in 8899) host=127.0.0.1;; *) exit 2;; esac
case $ctx in 32768|131072|262144);; *) exit 2;; esac
nodes=(3 1 2 4)
ip=${FABRIC_A}.${nodes[$rank]}
net=$(ip -o addr show |awk -v ip="$ip/" 'index($4,ip)==1 {print $2}')
test -n "$net"
docker image inspect "$IMG" >/dev/null
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -z "$(ss -Htl "sport = :$port")"
awk '/MemAvailable:/ {exit $2<115343360}' /proc/meminfo
sw=$(free -m|awk '/Swap:/ {print $3}'); [ "$sw" -lt 1024 ] || { echo "swap in use: ${sw}M"; exit 1; }
dir=/var/tmp/models
kit=$dir/ling33-runtime
test -f "$kit/READY"
test -s "$dir/$MDIR/config.json"
test -s "$kit/pinned/vllm/__init__.py"
mkdir -p /var/tmp/ling33-cache
extra=()
if [ "$rank" != 0 ]; then extra+=(--headless); fi
if [ -n "$SPEC" ]; then test -f "$kit/DRAFT_OK"; extra+=(--speculative-config "$SPEC"); fi
extra+=("${VARGS[@]}")
envs=(); for e in "${ENVS[@]}"; do envs+=(-e "$e"); done
for m in "${MOUNTS[@]}"; do envs+=(-v "$m"); done
docker run --restart no --name ling33-tp4 --label lane=ling33-tp4 --label arm="$arm" -d --gpus all --network host --ipc host \
 --memory 110g --memory-swap 110g --ulimit memlock=-1:-1 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband \
 -v "$dir/$MDIR:/models/Ling-3.3-flash-NVFP4:ro" -v "$dir/Ling-3.3-flash-dspark:/models/Ling-3.3-flash-dspark:ro" \
 -v "$DRAFT_CFG:/models/Ling-3.3-flash-dspark/config.json:ro" -v "$kit/pinned:/pin:ro" -v /var/tmp/ling33-cache:/cache \
 -e PYTHONPATH=/pin -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_HOST_IP="$ip" -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm \
 -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TC=106 -e NCCL_IB_SL=3 \
 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ADDR_RANGE=${FABRIC_A}.0/24 \
 -e NCCL_SOCKET_IFNAME="$net" -e GLOO_SOCKET_IFNAME="$net" -e TP_SOCKET_IFNAME="$net" -e NCCL_NVLS_ENABLE=0 -e NCCL_CROSS_NIC=0 -e NCCL_IB_MERGE_NICS=0 -e NCCL_CUMEM_ENABLE=0 \
 "${DARGS[@]}" "${envs[@]}" --entrypoint python3 "$IMG" -m vllm.entrypoints.cli.main serve /models/Ling-3.3-flash-NVFP4 \
 --served-model-name Ling-3.3-flash --host "$host" --port "$port" --tensor-parallel-size 4 --distributed-executor-backend mp --nnodes 4 --node-rank "$rank" \
 --master-addr ${FABRIC_A}.3 --master-port 29551 --max-model-len "$ctx" --max-num-seqs "$SEQS" --max-num-batched-tokens "$BATCH" --gpu-memory-utilization "$GMU" \
 --kv-cache-dtype "$KVD" --moe-backend "$MOE" --compilation-config "$COMPILE" \
 --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"\n\nI should stop thinking and answer directly now.\n</think>"}' \
 --reasoning-parser ling3 --tool-call-parser ling3 --enable-auto-tool-choice --trust-remote-code "${extra[@]}"
