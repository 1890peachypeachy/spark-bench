#!/usr/bin/env bash
# Build the RoCE collectives overlay on all four nodes.
cd "$(dirname "$0")"
for h in spark1 spark2 spark3 spark4; do (
 ssh "$h" 'mkdir -p ~/ling33/kit'; rsync -a docker "${h}:ling33/kit/"
 ssh "$h" 'bash -s' <<'R'
cd ~/ling33/kit/docker && nice docker build -t ling33-sparknet:v1 -f Dockerfile.sparknet . > build.log 2>&1 || tail -5 build.log
docker run --rm -v /var/tmp/models/ling33-runtime/pinned:/pin:ro -e PYTHONPATH=/pin --entrypoint python3 ling33-sparknet:v1 -c 'import vllm,sparknet;from importlib.metadata import entry_points as e;print(vllm.__version__,sparknet.__file__,[x.name for x in e(group="vllm.general_plugins")])' 2>&1 | tail -2
R
) 2>&1 | sed "s/^/$h: /" & done; wait
