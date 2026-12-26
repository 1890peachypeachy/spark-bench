# Ling 3.3 Flash TP4 hill climb

Each file in `exp/` is one arm. `launch-exp.sh RANK ARM` with an empty arm matches `../launch.sh`, except that it tolerates up to 1 GB of leftover swap. `run_arms.sh` runs on rank 0, tests arms in order on loopback 8899 and logs to `ledger.log`.

`nodraft-hc.log` is the no-draft reference: 15.47 tok/s single stream, 1,745 tok/s cold prefill at 18.8K tokens, 0.48 s warm follow-up, 50.7 and 81.6 tok/s total at 4 and 8 streams. It allowed only 8 sequences, so its 16 and 32 stream rows measure queueing.

`hc_bench.py` changed after that run: single-stream rows are now the median of three, the warm-up is short and the 32-stream row is gone. Prompts and token counts are the same.
