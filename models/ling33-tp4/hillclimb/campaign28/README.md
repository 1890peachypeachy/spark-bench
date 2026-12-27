# Ling 3.3 Flash TP4, campaign28 (2026-12-27 PT)

Five boots on four DGX Spark, one change each, against the live `d26k5_il5_opt1` (opt1). Nothing was promoted. Opt1 was restored in its original containers and the alias smoke passed.

Results: `../../../../results/2026-12-27-ling33-tp4-campaign28.json`.

## Result

| Arm | C1 temp 0 | C1 temp 0.7 | Cold PF 18.8K | Cold PF 137K | Solo chunk | C8 | C16 | Verdict |
|---|---|---|---|---|---|---|---|---|
| opt1 control A | 68.23 | 67.43 | 1922.9 | 1884.8 | 5376 | 155.3 | 166.8 | control |
| BATCH 7168 | 68.72 | 68.21 | 1897.3 | 1856.8 | 7168 | 165.9 | 175.0 | reject |
| CSA tile 128 MiB | 69.73 | 67.85 | 1924.1 | 1889.1 | 5376 | 169.3 | 174.0 | reject |
| probabilistic draft | 68.15 | 68.13 | 1926.1 | 1886.5 | 5376 | 164.6 | 169.8 | reject |
| opt1 control A2 | 68.26 | 67.74 | 1917.2 | 1882.3 | 5376 | 166.5 | 169.3 | control |
| A/A spread | 0.04% | 0.46% | 0.30% | 0.13% | | 7.0% | 1.5% | |

All rates are tok/s. C8 and C16 are medians of three trials. **Targets not met:** cold prefill 2000 and C1 75.

These numbers come from a new harness (12 fixed prompts, `ignore_eos`, 1024 tokens). Do not compare them with the earlier 65.8 C1 or 186 C16.

C1 by category, control mean, temp 0.7: math 83, json 75, code 71, prose 41. Accept length is 5.4, 4.8, 4.5, 2.6. Draft rounds are 15.3 to 16.0 per second in every category, so the spread is acceptance.

## Gates

| Gate | Outcome |
|---|---|
| 16-task quality | 15/16 in all arms, only the known `math_03` |
| Tool round trips (1 + 8 concurrent) | 9/9 in all arms |
| Needles at 137K, 200K, cold and warm | pass in all arms |
| Needles at ~261K | pass in four arms; **control A not tested** (harness bug, fixed for later arms) |
| Append-only, shared-prefix divergence, eviction then resume | pass in all arms |
| Order-dependent ledger | pass except BATCH 7168: one repeat lookup answered `Kestrel` for `Mallow` |
| Preemptions | 0 |
| Server finished = requests sent | every section except the failed 261K request in control A |
| Worst decode gap, 30K prefill under 4 streams | 1.11 to 1.12 s |
| Worst decode gap, 137K prefill under 4 streams | 1.25 to 1.36 s (control itself spans 1.25 to 1.36) |
| SM clock under load | 2184 MHz median on all ranks |
| Lowest available memory | 9.1 GiB |

The ledger mismatch is one sample and unexplained. Both asks were cache hits at temperature 0. Ledger text differs per arm, so it cannot be attributed to the batch size. Check it before any reuse of BATCH 7168.

## Skipped

- **K4:** already measured on 12-26 (`d26k4_il5_opt1`, C1 59.4, accept length 3.46).
- **W4A4 and BATCH 6656:** failed earlier; not replayed.
- **Schedule threshold:** inspected, not changed. 1792 applies only with more than one request, so it cannot move solo cold prefill.
- **Not run:** SEQS 32, prefix-cache retention, DirectMesh 0.9.4, long-prefill threshold 896.
- **Not run:** a graded quality set larger than 16 tasks, and top-k logprob comparison.

## Next bottleneck

Cold prefill stays near 1,900 tok/s from 18.8K to 137K, at 5376 or 7168 tokens per chunk, and with either CSA tile size. That points to per-token compute, not chunk or tile overhead. Profile one 5376 chunk next (`--profiler-config` is already on) and split the time between the NVFP4 MoE, the FP8 trunk, attention and collectives.

For C1, a step is about 63 ms. Reaching a 75 mean needs about 10% faster steps or much better prose acceptance.

Under concurrent load, a 137K prefill takes 133 s and each running stream advances about 3 steps per second.

## Files and rerun

- `runner28.py`: preflight, idle drain, lock, swap, benchmark, recovery. `bench28.py`: harness. `summarize28.py`: summary. `quality.sh`: sandboxed quality check.
- `exp/`: arm files. `overlay/`: launcher, env chain and vLLM overlays mounted by opt1. `csa128.py` was `csa1225.py` with `(16 << 20)` changed to `(128 << 20)`.
- Offline tests: `python3 test_campaign28.py`.

Set `LING_WORKERS` (three `user@fabric-ip`) and `LING_ALIAS_URL` before running. They were hard-coded in the executed copy and removed here, as were the fabric prefixes in `overlay/`. Start it as a user unit with `ExecStopPost=... runner28.py restore`; pass the variables with `-E`.

## Left on the fleet

- Head `~/ling33/campaign28/`: `campaign.log`, `run/<arm>/{bench.json,bench.log,quality.json,clocks.txt,engine-rank0..3.log}`, `run/original.json`.
- Workers `~/ling33/campaign28/kit/`.
- One stopped container per arm per node, named `ling-c28-<arm>-<id>`.
