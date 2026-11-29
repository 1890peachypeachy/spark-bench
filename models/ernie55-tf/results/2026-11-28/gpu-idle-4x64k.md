# ERNIE-5.5 TF TP4: where the 4×64K GPU idle goes (2026-11-28 17:07–17:16 PT)

Run `eprof-cpu` traced the production binary `8fb88da2ded2` (TensorFold `feat/ernie55` `da2c2dc`, x4 indexer split on
by default) on the isolated port `127.0.0.1:8899`. Clean: 14 requests. Rank 0 ran under nsys with
`--trace=cuda,nvtx,osrt`.

- CPU IP sampling and context switches were requested but not collected, because spark3 has
  `kernel.perf_event_paranoid = 4`. Sampling needs ≤ 2 or root.
- Host CUDA API calls and OS runtime calls were collected, which is enough to attribute the gaps.
- Tool: `hillclimb/gap_attrib.py`. It attributes each GPU gap of 20 µs or more to the host call in progress at the
  gap's midpoint.

## Result

| phase | span | GPU idle |
|---|---|---|
| 1 stream, 64K | 6.2 s | 3.2% |
| 4 streams, 64K | 13.0 s | 9.1% (10.5% in the morning trace, before the x4 split) |
| 4 streams, short | 13.6 s | 3.2% |

Of the 1,178 ms idle at 4 streams × 64K:

| attributed to | ms | share of span |
|---|---|---|
| `cuMemAlloc_v2`, 3 calls of 217–306 ms | 794 | 6.1% |
| `clock_nanosleep` (host sleep before `put_words`) | 72 | 0.6% |
| `cuGraphInstantiateWithFlags`, 8 captures | 53 | 0.4% |
| `cuGraphLaunch` | 39 | 0.3% |
| gaps under 5 µs (launch bubbles) | 195 | 1.5% |

## Why

The allocations are sequence-slot creation. `Engine.bind` allocates a `KvCache` for the full `--context 262144` per
slot: about 4.3 GiB, plus zero-fill. All 4 calls happen in the phase's first 1.7 s, while the 4 streams are admitted.

The engine keeps slots 0–3 pooled (`pooled_slots = 4`) and frees slots 4 and up on release. As a result:
- The short 4-stream phase that followed made no allocations.
- Steady-state idle at 4 streams × 64K is about 3%, the same as the other phases.

## Implications

- **1–4 sessions:** a one-time stall of about 0.8 s after each server start. No steady-state lever.
- **5–8 sessions:** slots 4–7 are allocated and freed per request, so each admission stalls every stream for about
  270 ms. Fix options, all exact:
  - allocate outside the decode critical path (background thread or async allocation), then bind when ready;
  - pre-allocate slots at boot;
  - pool all slots, which costs about 4.3 GiB per extra slot per Spark.
- **Optional:** pre-allocate the 4 pooled slots at boot to remove the first-burst stall after each restart.
- **Smaller items:** about 1% of host sleep plus graph captures and launches, and about 1.5% of launch bubbles.
