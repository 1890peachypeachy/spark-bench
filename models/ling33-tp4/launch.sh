#!/bin/bash
# Xylolabs 28a45d8c dev872 + fleet TP4 transport from Ling-3.2 tuned.
set -euo pipefail
rank=$1; port=$2; ctx=$3; draft=$4
case $rank in 0|1|2|3);; *) exit 2;; esac
case $port in 8899) host=127.0.0.1;; *) exit 2;; esac
case $ctx in 32768|131072|262144);; *) exit 2;; esac
case $draft in 0|5);; *) exit 2;; esac
nodes=(3 1 2 4)
ip=10.73.0.${nodes[$rank]}
net=$(ip -o addr show |awk -v ip="$ip/" 'index($4,ip)==1 {print $2}')
test -n "$net"
test "$(docker inspect ling33-base:dev845 --format '{{.Id}}')" = sha256:3cc9fac62fb72e6f1f7512fd01b6da3662d9412cd044bc81f2362fed12aa203e
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -z "$(ss -Htl "sport = :$port")"
awk '/MemAvailable:/ {exit $2<115343360}' /proc/meminfo
test "$(free -m|awk '/Swap:/ {print $3}')" = 0
dir=/var/tmp/models
kit=$dir/ling33-runtime
test -f "$kit/READY"
test -s "$dir/Ling-3.3-flash-NVFP4/config.json"
test -s "$kit/pinned/vllm/__init__.py"
mkdir -p /var/tmp/ling33-cache
extra=()
if [ "$rank" != 0 ]; then extra+=(--headless); fi
if [ "$draft" = 5 ]; then
 test -f "$kit/DRAFT_OK"
 extra+=(--speculative-config '{"method":"dspark","model":"/models/Ling-3.3-flash-dspark","num_speculative_tokens":5,"attention_backend":"TRITON_MLA","enable_adaptive_verification":false}')
fi
seqs=8
docker run --restart no --name ling33-tp4 --label lane=ling33-tp4 -d --gpus all --network host --ipc host \
 --memory 110g --memory-swap 110g --ulimit memlock=-1:-1 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband \
 -v "$dir/Ling-3.3-flash-NVFP4:/models/Ling-3.3-flash-NVFP4:ro" -v "$dir/Ling-3.3-flash-dspark:/models/Ling-3.3-flash-dspark:ro" \
 -v "$kit/draft.json:/models/Ling-3.3-flash-dspark/config.json:ro" -v "$kit/pinned:/pin:ro" -v /var/tmp/ling33-cache:/cache \
 -e PYTHONPATH=/pin -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_HOST_IP="$ip" -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm \
 -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TC=106 -e NCCL_IB_SL=3 \
 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ADDR_RANGE=10.73.0.0/24 \
 -e NCCL_SOCKET_IFNAME="$net" -e GLOO_SOCKET_IFNAME="$net" -e TP_SOCKET_IFNAME="$net" -e NCCL_NVLS_ENABLE=0 -e NCCL_CROSS_NIC=0 -e NCCL_IB_MERGE_NICS=0 -e NCCL_CUMEM_ENABLE=0 \
 --entrypoint python3 ling33-base:dev845 -m vllm.entrypoints.cli.main serve /models/Ling-3.3-flash-NVFP4 \
 --served-model-name Ling-3.3-flash --host "$host" --port "$port" --tensor-parallel-size 4 --distributed-executor-backend mp --nnodes 4 --node-rank "$rank" \
 --master-addr 10.73.0.3 --master-port 29551 --max-model-len "$ctx" --max-num-seqs "$seqs" --max-num-batched-tokens 2048 --gpu-memory-utilization 0.84 \
 --kv-cache-dtype fp8 --moe-backend marlin --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
 --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"\n\nI should stop thinking and answer directly now.\n</think>"}' \
 --reasoning-parser ling3 --tool-call-parser ling3 --enable-auto-tool-choice --trust-remote-code "${extra[@]}"
