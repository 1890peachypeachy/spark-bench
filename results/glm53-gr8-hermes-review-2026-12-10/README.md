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

## Part 2: KV / sequence lessons from the Ergo, Ling, ERNIE and GLM Antigravity sessions (2026-12-10 evening)
Sources: Antigravity on victor-mb-pro (`~/.gemini/antigravity/conversation_summaries.db`, FTS text of e1c02762 GLM,
9e2ea698 Ergo and 02e5ef4b Ling); the spark-ergo, Ling-Tuned, ERNIE and glm-5.3-exlr8 fork repos; live spark3 g6m4.r0.err.

### Biggest finding: Hermes, not gr8, breaks the KV prefix
- Since the 01:27 UTC boot: 109 reuse lines. Every hit reused all of its LCP (retained = floor64(lcp)).
- 10 large misses (>20K recomputed) account for ~430K of the ~645K computed prompt tokens (~67%).
- 4 of the 5 mid-history partial hits (req 8/52/84/100) line up to the minute with Hermes Brush
  `proactive_prune` commits (17:44, 18:02, 18:26, 18:43 PST). Each commit rewrote old tool results in place
  (e.g. msg 9 of 362 became a `[SKILL_PRUNED ...]` stub, seen in a request dump), so 26-54K tokens had to be
  prefilled cold again.
- Cause: `compression.proactive_prune_tokens: 96000` in all 17 profiles, which equals the Hermes prompt p50 (~93-101K).
  The cold-clock prune does NOT fire: the Tailscale CGNAT base_url counts as local, so it is "never cold".
- Within a session, the system prompt and tool JSON are byte-stable. Sessions of the same profile share 45-60K chars
  of system prompt.
- Proposed fix (needs Victor's approval, Hermes config only): set proactive_prune_tokens to 0 (or >=400K) for
  profiles that run on the gr8 lane. Cost: longer contexts. Measured solo decode is 32.2 tok/s at 48-128K vs 31.3 at
  >128K, so decode is flat past 48K.

### SSD KV store is full and churning
- The store sits at 30.4K of 30.6K blocks, with 71-72 entries / 26-27 prefixes.
- Over 4,517 s: 15.1 GB spilled, 5.2 GB restored (all of it right after boot), 9 entries (13.4 GB) dropped.
- req 2 (an 81K chat resumed after boot) found only the 768-token system prefix.
- Option: size=100G -> 200G, which the fork examples already use. spark4 has 208G free; with +100G it keeps ~108G.
  Needs a restart. Measure the drop rate before and after.

### Headroom
- MemAvailable is 4.4-4.8 GiB per node now, vs 11.74 GiB at boot.
- Ergo lesson: size from free memory after the peak prefill, not at idle. 14 GiB/rank KV took spark3 to 347 MiB.
- Do not add memory-hungry knobs (prefill 8192, bigger CAP, KV_SHARE_PAGES) until peak free memory has been sampled.

### Lessons table (from the readers)
| Lesson | Source | gr8 status |
|---|---|---|
| REUSE_GRID=64 | GLM E7 | live |
| SSE early headers / keepalive | Ergo/GLM | live |
| TC=106/SL=3 on every RDMA path | Ergo (+41% prefill) | live (FABRIC_TC=106); QoS active |
| MTP from per-position acceptance | Ling (MTP2 won) | live 73/49/31% -> keep MTP 3 |
| Thinking budget + replay gate | Ling v13 | not set on gr8; replay script at Ling-Tuned bench/reasoning_replay.py (case builder not committed) |
| Seq slots sized to real concurrency | Ling (48->16 freed 2.5 GiB) | SESS 8 vs Hermes C1-2: worth measuring what SESS 4 frees |
| Prefill chunk 4096 vs 8192 | Ergo (8192 +4 GiB) / Ling (4096 better on L2) | keep 4096 (no headroom) |
| BF16 vs FP8 KV | Ling (+20% live decode, vLLM Triton smem) | keep fp8 (vLLM-specific cause) |
| INT4 KV on v1.8.0 | GLM E6 (rejected on v1.2.0) | never retried |
| CP_R2 / CP_STEP_ROWS+SEG / CP_STRIPE | gr8 docs | never tried |
| GR8_S2_KEEP_MS (#275) | Ergo session | not shippable on v1.8.0 without a rebase |
| Mixed greedy+sampled PAD bug gate | ERNIE 8e39898 | add c8-mix probe to the gr8 gate |
| Loop watchdog (acceptance ~1.0 for >30 s) | Ling bf16-state loop at 133K | not present |
| Idle-gated restarts (60 s running=0) | Ling | adopt for any A/B restart |
| "exact 1/4" since MTP=3, MOE_UNION_CAP=32 is lossy | GLM hill-climb | open; README "strictly lossless" claim is wrong |

## Part 3: Kindling "golden" GLM-5.3 1.0 + Tessera (x.com/mmastrac/status/2131218615810863486, 2026-12-11 UTC)
- HF kindlingai/glm-5.3-exlr8-k2-k3-k4 tag v1.0 (52099cbcee, set id 2faf08f3...). History was squashed on 12-09.
  Changes: dense core re-encoded at K6 mul1-f16, kv_b as int8 g64, K4 experts of layers 43-67 re-encoded pmul1x,
  new safetensors manifests qh280/qh322/qh387 (tuned norms and expert scales, no extra bytes).
- KL on model-written text: bit280 0.0462 -> 0.0446 (-3.3%); qh280 0.0430 (-6.9% vs 0.7 bit280, same 274 GB);
  bit387 0.0210 (371 GB).
- **gr8 cannot load 1.0.** It needs an exlr8-v4 reader (int8 g64, mul1-f16, pmul1x, safetensors manifests), and
  index-slices/ was removed. The card says to use tag v0.7 for existing engines. "Supported today" means Tessera only.
- Tweet card (Tessera, bit387, TP4, kfly, vision): max context / KV pool **163,840**. C1 code 65.5 / prose 34.7 /
  structured 82.5; prefill 8K 1,713 / 32K 1,514 / 128K 1,366; total C1 47.2, C2 74.0, C4 70.2, C8 98.6.
  bit387 does not fit Hermes (prompt p90 239K, max 506K).
- Tessera (kindlingai/tessera, MIT, v0.7.0 2026-12-11, created 2026-11-09): recipe examples/recipes/glm53-gb10x4
  pins **our exact weights 9e25c28 bit280**, with max_model_len 1048576, slots 8, kv fp8, reuse_prefix, moe tp,
  sums arx. It has none of our gr8 levers: busy guard, SSD store, share limit, DSpine2, PLD/ngram.
- kfly drafter and the vision sidecar are CC BY-NC-ND 4.0, so business use needs a licence check. DFlash2 is Apache 2.0.
- gr8 upstream has had no commits since 2026-12-08, while Kindling's activity is in tessera, cli and recipes.
- Kindling's own gr8 4x recipe (kindlingai/recipes glm-5.3/dgx-spark/4x/exlr8-fp8kv-gr8) uses
  KV_STORE ...size=200G,keep=**sessions** and GR8_KV_SHARE_PAGES=1. Our lane runs keep=**all** at 100G.
  keep=all also stores first-turn snapshots (one-shot aux and cron calls), which push out real conversations;
  keep=sessions stores a run only after a continuation hit (gr8 docs/DEEPSEEK.md:215-216, GLM-5.3.md:161-171).
  This matches the observed store churn.

## Part 4: Staging GLM-5.3 1.0 + kfly + vision + Tessera 0.7.0 (started 2026-12-10 19:11 PST)
Thread (fxtwitter conversation API): only links are HF kindlingai/glm-5.3-exlr8-k2-k3-k4 and github kindlingai/tessera
(0.7.0); mmastrac: "does need the latest Tessera".

Weight diff v1.0 tag (a79b2811ef) vs our live 9e25c28 (HF blob oids):
| group | status | files | GB |
|---|---|---|---|
| dense | changed | 78 | 11.1 |
| experts k4, layers 43-67 (+ their .index) | changed | 25 (+25) | 121.3 (+0.3) |
| experts k2 / k3 / other k4 | same | 75 / 76 / 50 | 181.2 / 276.5 / 242.5 |
| manifests | 11 changed, 4 new (qh280/qh322/qh387 safetensors) | | 0.9 |
| index-slices | removed (gr8 uses these) | 75 | 4.3 |
Total v1.0 = 838.4 GB / 799 files; 132.7 GB changed. Our nodes hold only 73 GB per-rank slices, so a full copy is needed.

Run (fleet-bulk-transfers split): spark1 640 files / 419.2 GB lands at /var/tmp/kindling/glm-5.3-exlr8-k2-k3-k4-v1.0
(local disk, not the NFS export: spark3 only has 640G free). spark2 159 files / 419.3 GB lands at
/var/tmp/kindling-stage/... and is pulled to spark1 over the fabric (rsync --bwlimit 400 MB/s to protect the gr8 RoCE lane).
Markers/logs: spark1:/var/tmp/kindling/run/{runner.log,FANIN_STATUS.log,VERIFY.log,VERIFIED.txt}, spark2:/var/tmp/kindling-stage/run.
Extras (spark1 /var/tmp/kindling): glm-5.3-kfly @6392786, glm-5.3-vision @main sha, tessera-0.7.0 (linux-arm64 binary,
SHA256SUMS-checked, + source at tag v0.7.0). Post-landing spark1 disk will be about 85% used.
Note: kfly is a Tessera drafter and DSpine2 lives in our gr8 fork. "DSpine2 at C1 + kfly at C2+" needs one of them
ported to the other engine.
