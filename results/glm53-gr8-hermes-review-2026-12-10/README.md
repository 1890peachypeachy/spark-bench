# glm53-gr8 — Hermes-fit review + upstream diff (2026-12-10, read-only)

No lane changes were made. Evidence: live `show-config`, `:8888/metrics`, spark3 `shim.log`
(~2,230-2,320 requests since 2026-12-06 depending on boot- vs line-windowing; current boot 98 requests), gr8 v1.8.0-dspine2 source
on spark3 (`/var/tmp/gr8-build/src-v180-dspine2`), GitHub API for upstream.

## Live state (verified)
- Image `gr8:v1.8.0-dspine2` on all 4 nodes, started 2026-12-11 01:27 UTC, 0 restarts.
- SESS 8, CAP 1,048,576, MTP 3, SHARE_LIMIT 49152, BUSY 120/20, DEC_IDX_E4M3, SSE keepalives, Hermes ngram.tab.
- Since boot: prefix-cache hit 93.5% (8.29M / 8.87M prompt tokens), mean TTFT 4.86 s, draft accept 70.7%.
- `gr8-roce-qos.service` active on spark1-4; `trust dscp` read back on spark1 only (sudo-less read empty on 2-4).

## Upstream
| Source | New since our base | Relevant to us? |
|---|---|---|
| bertholomus recipe v3.4 (c315669, 3f4ccf2, b21c3f5) | rebase on stock gr8 v1.7.1; DISPRAM=1, PF_ATTN_FP8, COMM_FP8, PF_RS; CONC=8 default | No new lever. We already run all of them on a newer engine (1.8.0). |
| kindlingai/gr8 after v1.8.0 | #711 prefill owner-row chunking (abort fix), #712 GLM JSON-mode think tags | Yes, small. Cherry-pick at the next image rebuild. No restart for them alone. |
| kindlingai/gr8 after v1.8.0 | #605 engram io_uring pad, #704/#705/#707/#713 qw38 | No (DeepSeek/Qwen paths). |

## Hermes-fit findings
1. **8192 silent output cap (historical, mostly fixed today).** gr8 gives a request with no `max_tokens`
   `max(SHARE_LIMIT - prompt, 8192)` (`sampling.rs:507-517`) = 8192 at Hermes prompt sizes. 1,543 / 2,230
   requests since 12-06 ran with it; 57 Hermes turns ended `length` at 8192. Today Hermes sends 98304
   (`model.max_tokens`), and the current boot shows 1 length stop in 98. A minority client still omits it
   (16 requests at 8192 this boot).
2. **Reasoning effort mapping.** Hermes `reasoning_effort: medium` (set 2026-12-10 for Ling) maps in gr8
   to GLM "High" (`thinking::nearest`, ties go higher). Delegation `xhigh` maps to "Max". All lanes share
   the `GLM-5.3-Flash-EXL3` alias, so Hermes per-model overrides cannot tell gr8 from Ling/Ergo.
3. **Thinking budget.** gr8 supports per-request `thinking_budget` and `DEFAULT_THINKING_BUDGET` (closes
   the think block at the budget, so answer room survives). Today's uncapped turns: p50 380, p90 2,362,
   max 15,024 output tokens; 2 of 71 > 8192. A tail-only cap (~8K) would touch ~3% of turns.
4. **SHARE_LIMIT not a measured problem.** 75% of requests exceed it (they decode "alone"), but per-stream
   wall-clock under concurrency is 17.0 tok/s (<48K, shared) vs 19.2 / 17.0 (>48K, alone). Not worth a boot.

## Suggested experiments (not run)
- A: `DEFAULT_MAX_TOKENS=32768` server default (covers clients that omit max_tokens). Low risk.
- B: thinking-budget A/B on a Hermes replay: off vs 8192 vs 4096, gate on tool-call agreement + exact checks.
- C: decide effort policy for the GLM-5.3 full lane (High vs Max) with the same replay.
- D: next image rebuild: cherry-pick #711 + #712.

`analyze_shim.py` reproduces the shim numbers.
