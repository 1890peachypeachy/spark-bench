# Ling TP4 maintenance evidence, 2026-12-26 PT

The snapshot matches Spark3 ~/ling33/day26/manual2120. hc26.py and lc26.py are copies of the harnesses in the parent directory on Spark3. The controller uses that machine's existing ~/ling33/kit and day26 files. This is a single-use run directory. Never invoke it against a different live lane or reuse a completed directory.

Unit ling-manual2120 runs sweep.py run with a four-hour limit. ExecStopPost runs sweep.py restore with a 50-minute stop timeout. The production alias stays closed during comparison. Original containers are archived by ID and restarted in rank order 1, 2, 3, 0. Verify restoration in ledger.log, all four original IDs, alias status, and endpoint inference. A STOP file here stops before the next arm.

Compare quality.json, hc.log and lc.log for each arm. Require all baseline passes, no regression in interactive latency, KV capacity or long-context recall, and repeatable throughput improvement before a separate promotion. C32 includes queuing at the 16-sequence limit. A complete marker records harness completion only. Review raw logs for errors and unrelated requests.
