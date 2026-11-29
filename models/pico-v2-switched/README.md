# Pico v2 (bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) on our 4 Sparks, SWITCHED fabric

## Operating it (the DeepSeek lane since 2026-11-29; replaced dsv41-native)
- `spark-lane up dsv41-pico`      lossless (default). `spark-lane up dsv41-pico-max` max-speed. Switching restarts in ~2 min.
- `spark-lane check dsv41-pico` runs the guards (per-rank weights/Engram/gates, key, disk) and starts nothing.
- Endpoint unchanged: http://100.99.120.29:8888/v1, model GLM-5.3-Flash-EXL3. Auth: key file ~/api-key on spark3 holds the literal
  `EMPTY` (matches `api_key: EMPTY` in every Hermes profile, so no profile edits). The originally generated key is kept as
  ~/api-key.generated-20261129. spark-lane sends `Authorization: Bearer EMPTY` on every probe.
- Thinking is per request and OFF by default: any of `reasoning_effort` (none|minimal|low|medium|high|xhigh|ultra|max|1-100),
  `reasoning.effort`, `reasoning.enabled`, `chat_template_kwargs.enable_thinking`, `thinking.type=enabled` turns it on;
  `none`/`thinking.type=disabled`/`enable_thinking=false` wins over everything. Verified live and through `hermes chat --reasoning none|high`.
  Reasoning comes back in `reasoning_content`.

Source of truth: ~/recipe-db/Pico-4x-DGX-Spark (upstream 79577e6). Our deltas live here.
- fleet.conf: switched. NEXT_DEV==PREV_DEV (rocep1s0f1 / roceP2p1s0f1; f0 ports are DOWN), NEXT_IP==PREV_IP==own fabric IP
  (10.73.0.x / 10.74.0.x), GID 3. Rank 0=spark3 (keeps 100.99.120.29:8888), 1=spark4, 2=spark1, 3=spark2.
  RANKn_HOSTNAME must equal `hostname` (spark-edf8, gx10-395e, spark-40a4, spark-bdce). USE_HAIRPIN=0.
- env.spark-fleet: abliterated (Keys wo_b L10-35), ctx 262144, served name GLM-5.3-Flash-EXL3, listen loopback + tailnet only.
- prepare-weights.local.patch: reuse the on-disk HF snapshot (OFFICIAL_DIR_PRESET / ABLIT_OVERLAY_PRESET) instead of a 475 GB
  download, and `find -L` so a symlinked checkpoint dir is walked.
- GOTCHA 1: CF_MLP_FILE is passed to every rank as an ABSOLUTE path. Under $HOME it only exists on rank 0, workers read
  "0 words, not 1384", rank 0 aborts rc 134 "socket read: peer closed". Put the gate files at the same path on all nodes
  (/var/tmp/dsgb10-cfmlp/).
- GOTCHA 2: LISTEN_ADDR must be specific addresses ("127.0.0.1 100.99.120.29"), never 0.0.0.0.
- GOTCHA 3: README says ~110 GiB free on ranks 1-3 (3 GiB Engram). Real Engram is 47 GiB per rank: plan ~120 GiB.
- GOTCHA 4: dsw_convert uses the GPU; with another lane holding it, rank 1 dies "cudaSetDevice(0): out of memory".
- Needs an API key (~/api-key on spark3); native has none.

## Measured 2026-11-29 (same abliterated checkpoint, same switch, temp 0, results/ + quality.py/bench.py/run_matrix.sh)
Speed (bench.py, 400 new tokens; per-stream tok/s | aggregate tok/s):
| streams | native | Pico lossless | Pico max-speed |
| 1  | 60 | 76 | 159 |
| 4  | 32 / 121 | 38 / 145 | 53 / 202 |
| 16 | 10 / 156 | 17 / 250 | 25 / 372 |
Quality (12 auto-scored questions + 3 executed coding tasks, thinking off AND on): all three configs 12/12 and 3/3.
Open-ended (8 prompts, 300 tokens, thinking off): no config matches another beyond the first ~100 characters, lossless vs
native included -> different engines diverge numerically at temp 0; divergence alone is NOT a quality signal.
Only artifact found: Pico max-speed repeats a word ("Why the the Sky is Blue", "establish a a reliable connection"),
deterministic, 0 in native and lossless.
Defaults differ: native THINKS by default (466 reasoning tokens on the 12 questions), Pico does not; force parity with
chat_template_kwargs {"enable_thinking": false|true} (works on both). PROFILE=<x> on the command line does NOT override .env.
Vendor claim (switchless ring + hairpin): 254 single, ~700 at 32. Not reproduced on a switch (159 / 372@16).
Open: a larger accuracy test (100+ graded problems) before trusting max-speed's pruning/relaxed acceptance.
