#!/usr/bin/env bash
# Fleet driver for jasontitus/dsv41-loop-eval (DeepSeek-V4.1-Flash-1017 looped reasoning, vLLM + Ray, TP4 on 4 GB10 Sparks).
# Runs on the Mac mini (control plane). Upstream = https://github.com/jasontitus/dsv41-loop-eval @ cc43112 (clone: ~/recipe-db/dsv41-loop-eval).
#
# Why this wrapper exists instead of upstream run_sparks_vllm_cluster.sh (deltas, all deliberate):
#   1. Upstream calls snapshot_download(local_dir=MODEL_DIR) and rsyncs 476 GB to workers. We ALREADY hold the verified native
#      checkpoint on all 4 nodes (sizes == Hub, sha256 VERIFIED 83/83), and spark4 has only ~287 GB free. We skip both.
#   2. Upstream uses one absolute $KIT_DIR on every node; our users differ (spark/spark2/spark3/spark4) -> shared /var/tmp path.
#   3. Fabric: Ray + NCCL are pinned to the CX7 RoCE fabric (10.73.0.x, rocep1s0f1, GID 3), never LAN/Tailscale.
#   4. Upstream grader runs model-written code UNSANDBOXED on Linux -> overlay/bench_data/lcb_eval.py routes it through a
#      locked-down docker container (--network none --read-only --cap-drop ALL).
#   5. node_setup.upstream.sh is the upstream NODE_SETUP_SH heredoc VERBATIM.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REL="$HOME/recipe-db/_dl/dsv41-loop-release/x/dsv41-loop-friend-eval-kit"   # extracted release kit (adapters + problems jsonl)
BASE=/var/tmp/dsv41-loop
KIT=$BASE/kit
MODEL=/var/tmp/models/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
HEAD_ALIAS=spark3
HEAD_FAB=10.73.0.3
# alias -> user@fabric-ip
fab(){ case "$1" in spark1) echo spark@10.73.0.1;; spark2) echo spark2@10.73.0.2;; spark3) echo spark3@10.73.0.3;; spark4) echo spark4@10.73.0.4;; *) return 1;; esac; }  # macOS bash 3.2: no assoc arrays
ALL="spark3 spark1 spark2 spark4"
WORKERS="spark1 spark2 spark4"
SBX_NAME=lcb-sandbox
SBX_IMG=python:3.12-slim
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"

log(){ echo "$(date '+%F %T') [dsv41loop] $*"; }

cmd_stage() {
  local W="$HOME/recipe-db/_dl/dsv41-loop-release/stage"
  [ -d "$REL" ] || { echo "release kit not extracted at $REL" >&2; exit 2; }
  rm -rf "$W"; mkdir -p "$W/kit"
  rsync -a --exclude bin --exclude 'adapters/r4bp-*' --exclude 'adapters/r5a-000225' --exclude 'adapters/r5a-000250' "$REL/" "$W/kit/"
  cp "$HERE/overlay/bench_data/lcb_eval.py" "$W/kit/bench_data/lcb_eval.py"
  mkdir -p "$W/kit/fleet" "$W/kit/patch"; cp "$HERE/node_setup.upstream.sh" "$HERE/dsv41loop.sh" "$W/kit/fleet/"; rsync -a "$HERE/fleet/" "$W/kit/fleet/"; [ -d "$HERE/patch" ] && rsync -a "$HERE/patch/" "$W/kit/patch/"; chmod +x "$W/kit/fleet/"*.sh
  [ -f "$W/kit/adapters/r5a-000300/loop.json" ] && [ -f "$W/kit/bench_data/problems_lcb60_plus.jsonl" ] || { echo "stage incomplete" >&2; exit 2; }
  $SSH $HEAD_ALIAS "mkdir -p $KIT"
  log "Mac -> $HEAD_ALIAS (small kit, ~$(du -sh "$W/kit" | cut -f1)); bulk weights are NOT moved"
  rsync -a "$W/kit/" "$HEAD_ALIAS:$KIT/"
  for w in $WORKERS; do
    log "fabric fan-out head -> $w ($(fab $w))"
    $SSH $HEAD_ALIAS "ssh -o BatchMode=yes $(fab $w) 'mkdir -p $KIT' && rsync -a $KIT/ $(fab $w):$KIT/"
  done
  log "stage done"
}

cmd_setup() {   # install vLLM nightly + ray + dsv41_loop on every node, detached, one log per node
  # FLEET DELTA: upstream's uv resolve fails on aarch64 (pytorch cu130 index shadows PyPI: "only requests==2.28.1 is available").
  # uv's own hint is --index-strategy unsafe-best-match; set via env so node_setup.upstream.sh stays verbatim. Verify torch CUDA after.
  for n in $ALL; do
    log "launching node setup on $n (detached) -> $BASE/setup.log"
    $SSH -n $n "mkdir -p $BASE && cd $KIT && UV_INDEX_STRATEGY=unsafe-best-match setsid nohup bash -c 'bash $KIT/fleet/node_setup.upstream.sh $KIT $KIT/vllm_loop 0; echo SETUP_EXIT=\$?' > $BASE/setup.log 2>&1 < /dev/null &" || log "WARN launch ssh on $n returned $?"
  done
}

cmd_status() {
  for n in $ALL; do
    echo "== $n: $($SSH $n "tail -n 3 $BASE/setup.log 2>/dev/null | cut -c1-200; echo; ls $KIT/.active_venv $KIT/.cuda_home 2>&1 | head -2; ($KIT/.venv/bin/python -c 'import vllm,ray;print(\"vllm\",vllm.__version__,\"ray\",ray.__version__)' 2>&1 | tail -1) ")"
  done
}


# env every Ray process must carry (fabric pinning). Mirrored in fleet/cell.sh for the serve process.
node_env() { cat <<EOF
export PATH=$KIT/.venv/bin:/usr/local/cuda/bin:\$HOME/.local/bin:\$PATH CUDA_HOME=/usr/local/cuda CUDA_PATH=/usr/local/cuda
export LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/sbsa-linux/lib LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/sbsa-linux/lib
export NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1 TP_SOCKET_IFNAME=enp1s0f1np1
export NCCL_IB_HCA=rocep1s0f1 NCCL_IB_GID_INDEX=3 NCCL_IB_ADDR_RANGE=10.73.0.0/24 HF_HUB_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
export C_INCLUDE_PATH=$BASE/pyinc/python3.12:$BASE/pyinc TRITON_CACHE_DIR=$BASE/cache/triton TORCH_EXTENSIONS_DIR=$BASE/cache/torch_ext TORCHINDUCTOR_CACHE_DIR=$BASE/cache/inductor FLASHINFER_WORKSPACE_BASE=$BASE/cache/flashinfer
export RAY_memory_monitor_refresh_ms=0 MAX_JOBS=2
export VLLM_CACHE_ROOT=$BASE/cache/vllm XDG_CACHE_HOME=$BASE/cache/xdg TORCH_HOME=$BASE/cache/torch
EOF
}

cmd_ray_up() {   # head on spark3 (fabric 10.73.0.3), workers join over the fabric. Requires the GPUs to be FREE (lane parked).
  for n in $ALL; do
    local ip; ip="$(fab $n)"; ip="${ip#*@}"
    if [ "$n" = "$HEAD_ALIAS" ]; then
      log "ray head on $n ($ip)"
      $SSH $n "$(node_env); ray stop --force >/dev/null 2>&1; ray start --head --node-ip-address=$ip --port=6379 --num-gpus=1 --disable-usage-stats 2>&1 | tail -3"
    fi
  done
  for n in $WORKERS; do
    local ip; ip="$(fab $n)"; ip="${ip#*@}"
    log "ray worker $n ($ip) -> $HEAD_FAB:6379"
    $SSH $n "$(node_env); ray stop --force >/dev/null 2>&1; ray start --address=$HEAD_FAB:6379 --node-ip-address=$ip --num-gpus=1 2>&1 | tail -2"
  done
  sleep 5
  $SSH $HEAD_ALIAS "$(node_env); ray status 2>&1 | sed -n 1,25p"
}

cmd_ray_down() { for n in $ALL; do $SSH $n "$(node_env); ray stop --force >/dev/null 2>&1; pgrep -fc '[r]ay::' || true" | sed "s/^/$n ray procs left: /"; done; }

cmd_sandbox_up() {   # one long-lived, locked-down container for grader-executed model code
  $SSH $HEAD_ALIAS "mkdir -p $BASE/sbx; docker rm -f $SBX_NAME >/dev/null 2>&1; docker run -d --name $SBX_NAME --restart no --user \$(id -u):\$(id -g) \
    --network none --read-only --cap-drop ALL --security-opt no-new-privileges --memory 2g --memory-swap 2g --pids-limit 512 --cpus 2 \
    --tmpfs /tmp:rw,size=128m -v $BASE/sbx:$BASE/sbx:ro $SBX_IMG sleep infinity >/dev/null && \
    docker exec $SBX_NAME python -c 'import socket,sys; \
try: socket.create_connection((\"1.1.1.1\",53),2); print(\"NETWORK OPEN - BAD\"); sys.exit(1)\n\
except OSError: print(\"sandbox: network blocked OK\")'; \
    docker exec $SBX_NAME sh -c 'touch /probe 2>&1 | head -1; echo rootfs-ro-check-done'"
}
cmd_sandbox_down() { $SSH $HEAD_ALIAS "docker rm -f $SBX_NAME"; }

cmd_run() {   # detached cell on the head: run <depth> <omega> <tag> <suite> [--no-lcb]
  [ $# -ge 4 ] || { echo "usage: run <depth> <omega> <tag> <suite> [--no-lcb]" >&2; exit 2; }
  $SSH -n $HEAD_ALIAS "cd $KIT && setsid -f bash $KIT/fleet/cell.sh $* > $BASE/cell-$3.out 2>&1 < /dev/null" || true
  log "cell $3 launched on $HEAD_ALIAS; follow: $0 tail $3"
}
cmd_tail() { $SSH $HEAD_ALIAS "tail -n ${2:-25} $BASE/cell-$1.out | cut -c1-240"; }

cmd_patch_apply() {
  for n in $ALL; do
    echo "=== patch-apply on $n ==="
    $SSH $n "$KIT/.venv/bin/python $KIT/patch/apply_engram_disk_v35.py && grep -n disk_offload $KIT/.venv/lib/python3.12/site-packages/vllm/config/engram.py | head -3"
  done
}

cmd_patch_test() {
  $SSH $HEAD_ALIAS "$KIT/.venv/bin/python $KIT/patch/test_engram_disk_v35.py"
}

case "${1:-}" in
  stage) cmd_stage ;;
  patch-apply) cmd_patch_apply ;;
  patch-test) cmd_patch_test ;;
  setup) cmd_setup ;;
  status) cmd_status ;;
  ray-up) cmd_ray_up ;;
  ray-down) cmd_ray_down ;;
  sandbox-up) cmd_sandbox_up ;;
  sandbox-down) cmd_sandbox_down ;;
  run) shift; cmd_run "$@" ;;
  tail) shift; cmd_tail "$@" ;;
  *) echo "usage: $0 stage|setup|status|ray-up|ray-down|sandbox-up|sandbox-down|run|tail" >&2; exit 2 ;;
esac
