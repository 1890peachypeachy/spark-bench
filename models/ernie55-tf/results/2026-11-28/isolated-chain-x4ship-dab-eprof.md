# ERNIE-5.5 TF TP4: isolated experiment chain (2026-11-28 08:14–09:18 PT)

Experiments served on `127.0.0.1:8899` (harness `dadccd1`, `4f6bafe`). Every arm was clean: request counts
exact, 0 foreign. Production `:8888` was off 08:01–09:18 (profile run, then this chain) and the recipe launcher
restored it at 09:18.

## x4ship: `TF_ERNIE55_IDX_SPLIT=16384` on w6-fix

Binary `b3e2b52c565c`, built from TensorFold `20a04fe` ("wave-6 concurrency experiments, all off by default",
local branch `exp/ernie55-wave6-on-fix`, not pushed yet).

fixval: **ALL PASS**.
- Gate: 17*23 and parallel tool calls.
- c8-mix: 0 PAD, greedy 4/4.
- Probes: no PAD. Mixed probe passed.
- Sampled-mix stress, 8 min: 113 requests, 0 bad, no guard events.
- 66K needle: cold and both warm checks.
- 64K long-context needle: 4/4.

64K long context, 4 streams, 2 reps per arm (tok/s):

| arm | IDX_SPLIT | per-stream median | slowest stream | aggregate |
|---|---|---|---|---|
| x4ship (08:42) | 16384 | 25.2 / 24.5 | 24.7 / 23.1 | 96.4 / 92.0 |
| x4-idxsplit (03:50) | 16384 | 25.0 / 26.2 | 23.6 / 23.9 | 92.6 / 95.2 |
| x2-learnrows | off | 23.7 / 23.4 | 21.8 / 21.5 | 85.9 / 83.4 |
| x3-draftstage | off | 24.4 / 23.2 | 22.7 / 22.3 | 89.1 / 87.3 |
| x5-nccl8 | off | 23.2 / 23.9 | 22.4 / 22.8 | 85.6 / 87.8 |

- Split vs off (means): per-stream 25.2 vs 23.6 (+6.7%), slowest stream 23.8 vs 22.3 (+7.1%), aggregate 94.1 vs
  86.5 (+8.7%).
- All 4 split reps beat all 6 off reps on all three measures. The chance of a complete separation from noise
  alone is 1 in 210.
- 2 streams at 64K: +2–4%, ranges overlap.
- Short context: neutral. Sweep aggregate at c1/c2/c4/c8: 33.9 / 54.9 / 82.6 / 110.5.
- Cold 66K: 38.0 s (1,724 tok/s).

## dab-off / dab-on: x3 draft staging, paired re-test

c2, short documents, greedy, thinking on. 10 fresh pairs plus 4 repeats of the wave-6 shortctx pair, the same in
both arms.

| arm, pairs | pairs with a collapsed stream (<30 tok/s) | median slower stream | median aggregate |
|---|---|---|---|
| staging off, 10 fresh | 6 | 27.8 | 54.2 |
| staging on, 10 fresh | 4 | 32.7 | 64.7 |
| staging off, wave-6 pair ×4 | 4 | 24.6 | 48.4 |
| staging on, wave-6 pair ×4 | 2 | 30.6 | 59.9 |

- Discordant pairs: 6 collapsed only without staging, 2 only with it (McNemar exact p = 0.29). Staging had the
  higher aggregate in 8 of 14 pairs. **Not established; not a ship candidate.**
- Greedy replies are not reproducible run to run. The same prompts in the same arm (o1–o4) gave different text
  hashes every time, so text identity cannot test a knob's exactness on this lane.
- The collapse itself is common: 10 of 14 pairs without staging. A c2 pair with no collapse makes ~66–71 tok/s;
  with one, ~46–54.

## eprof-long: 64K decode profile

Isolated (clean: 14 requests), w6-fix, no split.

| phase | span | GPU busy | top kernels (share of busy time) |
|---|---|---|---|
| 1 stream, 64K | 5.5 s | 97.2% | qmmf<3,16,64> 26.0, mxfp4_w13_situ 16.4, roce_gather 10.7, mxfp4_w2_combine 10.0, lm_head_bf16 5.9, dsa_select_topk 3.8, router_fused 3.5, hca_attn_mma 3.3, dsa_indexer_scores_fp8 3.2 |
| 4 streams, 64K | 14.7 s | 89.5% | mxfp4_w13_mma 17.4, fp8_gemm_b128_mma 13.6, mxfp4_w2_mma 11.4, roce_gather 11.0, dsa_indexer_scores_mma_tab 9.1, qmmf<4,32,64> 4.5, AllReduce bf16 4.3, hca_attn_mma_tab 4.0 |
| 4 streams, short | 13.6 s | 96.3% | qmmf<3,16,64> 17.4, mxfp4_w13_situ 16.8, roce_gather 12.3, mxfp4_w2_combine 10.1, mxfp4_w13_mma 6.3, fp8_gemm_b128_mma 4.7, mxfp4_w2_mma 4.1, lm_head_bf16 3.7 |

- Without the split, the indexer is 9.1% of 4-stream 64K decode. That matches x4's gain there.
- Leads:
  - The GPU sits idle 10.5% of the time at 4 streams × 64K, against ~3–4% in the other phases.
  - lm_head bf16 is 5.9% of single-stream 64K decode. The GLM lane gained +3.1–3.7% from a q8 head.
  - roce_gather is 11–12% in every phase.

## Prompt-cache note (x4ship 66K block)

WARM 66K+3312 missed the cache (cached 0, 39.9 s instead of ~2.7 s).
- The 6 GiB cache was full of 76K-token test documents.
- Storing the 66K+450 turn dropped the shared 65K parent under the superseded-ancestor rule (evicted 86→99), so
  the sibling branch found no match.
- This is cache policy, not the split: a sibling branch off a long prefix misses when the cache is full.
