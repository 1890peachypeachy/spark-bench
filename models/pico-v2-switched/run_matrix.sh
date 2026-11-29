#!/bin/bash
# Driver: for each config, bring it up, run quality.py + bench.py on spark3, save results. Ends with native up.
set -u
export PATH="/Users/agent/.local/bin:$PATH"
S=$HOME/.hermes/profiles/spark/cache/scratch
R=$S/results2; mkdir -p $R
scp -q $S/quality.py $S/bench.py spark3:~/
run_cfg() {  # name keyarg : quality only, thinking off then on (speed was measured in round 1)
  n=$1; k=$2
  for m in off on; do
    echo "=== $n: quality think=$m"; ssh spark3 "THINK=$m python3 ~/quality.py http://127.0.0.1:8888/v1 GLM-5.3-Flash-EXL3 /tmp/q_${n}_$m.json $k" 2>&1 | tail -2
    scp -q spark3:/tmp/q_${n}_$m.json $R/q_${n}_$m.json
  done
}
pico_stop() { ssh spark3 'cd ~/Pico-4x-DGX-Spark && ./ds41f-4xgx10-switchless/engine/server/service.sh stop 2>&1 | tail -1'; }
pico_up() {   # profile
  # .env is sourced AFTER the environment, so PROFILE=<x> on the command line is overridden: edit .env instead.
  ssh spark3 "cd ~/Pico-4x-DGX-Spark && sed -i 's/^PROFILE=.*/PROFILE=$1/' .env && grep '^PROFILE' .env && export PATH=\$HOME/.cargo/bin:\$PATH && timeout 1000 ./start.sh" 2>&1 | grep -E '^PROFILE|profile=|serving:|ERROR|exited' | head -4
}
date; echo "##### NATIVE (make sure Pico is stopped and native is up)"
pico_stop
spark-lane up dsv41-native 2>&1 | grep RESULT
run_cfg native ""
echo "##### stop native, start Pico max-speed"
spark-lane down dsv41-native 2>&1 | grep RESULT
pico_up max-speed; run_cfg pico_max '~/api-key'; pico_stop
echo "##### Pico lossless"
sleep 5; pico_up lossless; run_cfg pico_lossless '~/api-key'; pico_stop
echo "##### restore native"
sleep 5; spark-lane up dsv41-native 2>&1 | grep RESULT
date; echo ALL-DONE
