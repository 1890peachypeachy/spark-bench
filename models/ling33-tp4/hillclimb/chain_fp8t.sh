#!/usr/bin/env bash
# Runs on spark3. Fan out the FP8 trunk over the fabric while an arm boots, merge on each node, then queue the arm.
set -uo pipefail
cd ~/ling33; D=/var/tmp/models/Ling-3.3-flash-fp8trunk; H=(spark@10.73.0.1 spark2@10.73.0.2 spark4@10.73.0.4)
until grep -q FETCH_DONE fetch.log; do grep -q FAIL fetch.log && exit 1; sleep 5; done
until grep -qE "ARM net5 stop|chain end" ledger.log; do sleep 5; done
sleep 25  # let the launch checks finish first
for h in "${H[@]}"; do ( rsync -a --exclude '*.part' $D "$h:/var/tmp/models/" && rsync -a merge_fp8_trunk.py kit "$h:ling33/" && ssh -n "$h" 'python3 -I ~/ling33/merge_fp8_trunk.py' ) 2>&1 | sed "s/^/$h /" & done
python3 -I merge_fp8_trunk.py 2>&1 | sed 's/^/local /' & wait
for h in "${H[@]}"; do ssh -n "$h" 'cd /var/tmp/models/Ling-3.3-flash-NVFP4-FP8T && sha256sum trunk-fp8-*.safetensors config.json model.safetensors.index.json' | sha256sum; done
( cd /var/tmp/models/Ling-3.3-flash-NVFP4-FP8T && sha256sum trunk-fp8-*.safetensors config.json model.safetensors.index.json ) | sha256sum
echo CHAIN_MERGED
while pgrep -f "^bash run_arms.sh" >/dev/null; do sleep 3; done
exec bash run_arms.sh fp8t5
