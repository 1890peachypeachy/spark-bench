# Ling 3.3 Flash vs NemoChonk-Flash-422B on four DGX Spark (2026-12-27 PT)

Question: which model serves the agents better, quality first, then speed. Evidence only; nothing is promoted.

## Arms

| Arm | Engine | Weights | Sampling | Reasoning |
|---|---|---|---|---|
| `ling` | vLLM, production `d26k5_il5_opt1`, containers as loaded | NVFP4 + FP8 trunk, DSpark k5 | temperature 1.0, top_p 0.95, top_k 20 | thinking on (default) |
| `nemo` | NemoChonk-Engine TP=4, `127.0.0.1:8890` | lossless | temperature 1.0, top_p 1.0, min_p 0.005 | `reasoning_effort: high` (default) |
| `fitq` | same engine | FITQ-2 3.5 bpw, only if verified in time | as `nemo` | as `nemo` |

One model at a time, never co-loaded.

## Suite

- `harness.py`: speed (single stream by category, cold and warm prefill at about 18K and 137K, 4/8/16 streams, worst decode gap during a 137K prefill), quality, agents, vision (NemoChonk only). Client-side timing on the serving head over loopback.
- `tasks.py` + `qc16.py`: 15 tasks from the Ling 16-task check (its vision task is left out; Ling's lane is untested for vision) and 44 harder ones, 3 repeats each.
- `agents.py`: 26 synthetic multi-step tasks with simulated tools and rule graders, 3 repeats each.
- `grade.py`: offline grading. Model-written code runs in a network-less, read-only, unprivileged `python:3.12-slim` container. `--blind` shuffles the writing samples and hides the model.
- `runner.py`: guarded run on spark1. It holds an exclusive lock, freezes the background FITQ-2 download around timed speed sections only, drains, and always restores the original Ling containers and the alias (also from `ExecStopPost`).

## Rerun

```bash
python3 tasks.py   # offline self-test of graders and reference solutions
# copy *.py to ~/h2h on the spark1 and spark3 hosts, then on spark1:
export H2H_LING="user@rank0 local user@rank2 user@rank3"   # fabric addresses, Ling rank order
python3 runner.py dryrun
systemd-run --user --unit=h2h --setenv="H2H_LING=$H2H_LING" -p RuntimeMaxSec=10h -p TimeoutStopSec=60min \
  -p ExecStopPost="/usr/bin/python3 -B $HOME/h2h/runner.py restore" /usr/bin/python3 -B -u $HOME/h2h/runner.py run
```

`touch ~/h2h/STOP` stops between phases. Raw outputs and logs stay in `~/h2h/run/` on spark1.

## Result (2026-12-27 PT)

| | Ling 3.3 | NemoChonk lossless | NemoChonk FITQ-2 |
|---|---|---|---|
| Single stream, mean tok/s | 60 | 69 | 92 |
| Cold long document (137K tokens for Ling, 125K for NemoChonk) | 73 s | 42 s | 21 s |
| Total tok/s, 4 / 16 streams | 90 / 141 | 143 / 241 | 168 / 255 |
| Long prompt during 4 streams, first token | 129 s | 257 s | 89 s |
| Quality | 162/177 | 175/177 | 174/177 |
| Agent tasks | 75/78 | 78/78 | 78/78 |
| Engine freeze during the run | none | none | one |

Pick: NemoChonk lossless as the candidate to soak-test; production stays on Ling until then. FITQ-2 is faster but froze once.
Confidence is moderate on quality and speed, low on stability.

Results, failures, limits and grading changes: `results/2026-12-27-h2h-ling33-nemochonk.json`.
