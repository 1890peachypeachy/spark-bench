#!/usr/bin/env bash
# Runs on spark3: wait for any running benchmark, then run the named arms detached.
cd ~/ling33
setsid nohup bash -c 'while pgrep -f "python3 -u [h]c_bench.py" >/dev/null; do sleep 5; done; exec bash run_arms.sh "$@"' _ "$@" >> runner.log 2>&1 < /dev/null &
sleep 1; pgrep -af run_arms.sh | head -3
