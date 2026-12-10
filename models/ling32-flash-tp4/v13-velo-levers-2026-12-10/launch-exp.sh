#!/usr/bin/env bash
# v13 experiment launcher: v12c settings + one per-arm delta from exp/<ARM>.env, on an isolated port.
# Usage: ./launch-exp.sh <rank 0-3> <arm>
set -euo pipefail
RANK="${1:?rank}"; ARM="${2:?arm}"
HERE="$(cd "$(dirname "$0")" && pwd)"

# ---- v12c baseline (copied verbatim from launch-hermes-v12.sh) ----
export IMAGE="ling32-vllm:v12-sparknet"
export NODE_IPS="10.73.0.3 10.73.0.1 10.73.0.2 10.73.0.4"
export MODEL_DIR="/var/tmp/models/Ling-3.2-flash-NVFP4"
export IB_HCA="rocep1s0f1,roceP2p1s0f1"
export NET_IF="enp1s0f1np1"
export FABRIC_CIDR="10.72.0.0/22"
export PORT=8888
export KVDTYPE=auto
export MAXLEN=262144
export HF_OVERRIDES=""
export GMU=0.84
export SEQS=16
export MAX_BATCHED=4096
export MTP=2
export EP=0
export EXTRA_DOCKER_ENV="-e BAILING_FLASHKDA=0 -e VLLM_USE_RUST_FRONTEND=0 -e LING32_SPARKNET=1 -e SPARKNET_ROCE_TOPOLOGY=direct -e SPARKNET_TRANSPORT=oneshot-switched -e SPARKNET_ROCE_HCA=rocep1s0f1,roceP2p1s0f1 -e SPARKNET_ROCE_TRAFFIC_CLASS=106 -e SPARKNET_ROCE_PROXY_CPU=fast -e SPARKNET_ROCE_TIMEOUT_MS=30000 -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=524288 -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=262144 -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=262144 -e SPARKNET_ROCE_SUBNETS={\"roceP2p1s0f1\":\"10.74.0.0/24\",\"rocep1s0f1\":\"10.73.0.0/24\"} -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_ALGO=Ring -e NCCL_PROTO=^LL128 -e NCCL_BUFFSIZE=4194304 -e NCCL_P2P_NET_CHUNKSIZE=524288 -e NCCL_NCHANNELS_PER_NET_PEER=2"
export VLLM_EXTRA='--enable-prefix-caching --async-scheduling --enable-mamba-shared-prefix-checkpoint --compilation-config {"pass_config":{"fuse_mla_dual_rms_norm":true,"fuse_rope_kvcache_cat_mla":true,"fuse_attn_quant":true}}'

# ---- experiment overrides ----
export PORT=8899
ENVF="$HERE/exp/$ARM.env"
test -f "$ENVF" || { echo "no $ENVF" >&2; exit 2; }
# shellcheck disable=SC1090
. "$ENVF"
echo "[launch-exp] arm=$ARM rank=$RANK port=$PORT mtp=$MTP mb=$MAX_BATCHED extra_add=${EXP_EXTRA:-}"
export VLLM_EXTRA="$VLLM_EXTRA ${EXP_EXTRA:-}"
exec "$HERE/launch-tp4.sh" "$RANK"
