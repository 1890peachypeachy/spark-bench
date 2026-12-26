# Ling 3.3 Flash on 4x DGX Spark: what others have tried

Researched 2026-12-25. Web and source reading only: no servers touched, no benchmarks run.

Labels used below:

- **MEASURED**: someone published a number with hardware and settings. Almost all are self-reported.
- **SOURCE**: read directly in code or checkpoint headers.
- **CLAIMED**: stated without enough detail to check.
- **INFERENCE**: my reasoning, not tested.

vLLM source was read at `999a4e760afe903c0e887dbf1969166fb621f077` (dev872). `hillclimb/launch-exp.sh` uses an image tagged `ling33-base:dev845`; I did not check whether its code matches.

## 1. Main finding: the 3.3 checkpoint has a BF16 trunk

I summed tensor bytes from the safetensors headers of three checkpoints (SOURCE).

| Component | Xylolabs/Ling-3.3-flash-NVFP4 (in use) | inclusionAI/Ling-3.3-flash | Tech2wild/Ling-3.2-flash-NVFP4 (tuned 3.2) |
|---|---|---|---|
| Routed experts | NVFP4, 308 GB | FP8, 548 GB | NVFP4, 313 GB |
| Attention | **BF16, 26.8 GB** | FP8, 13.2 GB | FP8, 13.4 GB |
| Shared experts | **BF16, 2.14 GB** | FP8, 1.07 GB | FP8, 1.09 GB |
| Dense MLP, layers 0-3 | **BF16, 1.01 GB** | FP8, 0.50 GB | FP8, 0.50 GB |

The trunk is read in full on every step. Only 8 of 512 routed experts are read per token.

INFERENCE, per rank at batch 1, using the 230 GB/s memory ceiling quoted by spark-ergo:

| Read per step | Size per rank | Time |
|---|---|---|
| BF16 trunk (now) | 7.5 GB | about 33 ms |
| FP8 trunk | 3.7 GB | about 16 ms |
| NVFP4 trunk | 2.1 GB | about 9 ms |
| 8 routed experts per layer | 1.2 GB | about 5 ms |

- The no-draft step today is 64.6 ms (15.47 tok/s). An FP8 trunk would remove about 16 ms, giving about 48 ms or 20-21 tok/s.
- That agrees with LingSante 3.1, the same architecture and size with an FP8/BF16 trunk: 20.6 to 22.6 tok/s without a draft on 4 Sparks.
- The trunk is read once per step whatever the draft length, so the saving also applies with DSpark.

How to get it:

1. Build a checkpoint with the Xylolabs routed experts and the official `inclusionAI/Ling-3.3-flash` tensors for everything else. This is how Tech2wild built the 3.2 weights ("routed experts NVFP4, everything else byte-for-byte the official FP8 release").
2. Use the FP8 `quantization_config` style from Tech2wild's `config.json`, with 3.3's own exclusion list. CSA indexer modules must stay excluded.
3. Port `fp8_nvfp4a16.patch` from https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark to this build. Stock Bailing FP8 code accepts only `routed_experts_quant_method: mxfp4` (`vllm/models/bailing_v3/common/quantization.py`).

Not checked: whether the patch applies cleanly to dev872, which FP8 block-128 linear kernel this build picks on sm_121, and ModelOpt `MIXED_PRECISION` as an alternative loader route.

## 2. Speed budget for 60-70 tok/s

INFERENCE. At 4.4 tokens per step, 60 tok/s needs a complete step (target, draft, verification) of 73 ms or less; 70 tok/s needs 63 ms. At chat acceptance of 3.2, 60 tok/s needs 53 ms.

- Today the target alone takes 64.6 ms with one token. Verifying 6 tokens reads more experts.
- 60 on code and math looks possible only after the trunk fix, one-shot collectives and a faster expert kernel are combined. Chat is much harder.
- I found no published Ling Flash result at 60 tok/s single stream on Sparks. The best is the tuned 3.2 at 47.6.

Cold prefill already measured 1,745 tok/s at 18.8K tokens in `hillclimb/nodraft-hc.log`, inside the 1,500-2,000 target.

## 3. Expert kernel options

### Humming (launch flag)

`--moe-backend humming`

- SOURCE: `fused_humming_moe.py` accepts NVFP4 weights with BF16 activations (this checkpoint is `W4A16_NVFP4`) and accepts SWIGLUSTEP, so all 68 MoE layers qualify. Auto selection tries Marlin first on GB10.
- MEASURED, GB10, closest evidence:
  - Dense NVFP4 W4A16 (Muse-Glimmer-30B), PR #70823, merged: 2,048-token prefill 2,191 to 1,366 ms (-38%), decode +1-3%, GSM8K 0.880 to 0.900. https://github.com/vllm-project/vllm/pull/70823
  - MXFP4 MoE (gpt-oss-20b), PR #71093, merged: prefill -8% to -12%, decode +1.5% at 1 stream, +3-4% at 8. https://github.com/vllm-project/vllm/pull/71093
- Nobody has published NVFP4 MoE Marlin vs Humming on GB10. Expect the MoE result to be nearer the gpt-oss one.

### b12x on 60 of 68 MoE layers (small patch)

- SOURCE: `expert_swiglu_limit_list` is 0 for layers 0-63 and 10 for layers 64-71. The model passes plain `silu` when the limit is 0. Only the last 8 layers use SWIGLUSTEP. The 3.2 config is identical.
- `--moe-backend b12x` therefore fails only because of layers 64-71. A patch in `select_nvfp4_moe_backend` (`vllm/model_executor/layers/fused_moe/oracle/nvfp4.py`) can return Marlin or Humming when `config.activation` is SWIGLUSTEP and b12x otherwise.
- The checkpoint is weight-only NVFP4, so b12x runs in W4A16 mode, the same activation precision as Marlin.
- The draft must then set its own `moe_backend`; `b12x` is not a valid name for an unquantized MoE.
- No GB10 benchmark of b12x against Marlin for NVFP4 MoE was found. Gain unknown.
- Related: #54669 (open) selects b12x before Marlin automatically, reports 18.5M prompt tokens served without a crash on SM121, and links repeated Marlin crash reports. https://github.com/vllm-project/vllm/pull/54669
- #54617 (open), W4A16 for small batches and W4A4 for large: only +1-2% on GB10 for Qwen3.8-Flash-Next. Low priority.

## 4. DSpark

SOURCE, `vllm/v1/worker/gpu/spec_decode/dspark/ling_config.py`:

- Adaptive verification raises "Ling MLA DSpark requires static verification". **`hillclimb/exp/net5adapt.env` should fail at startup.**
- `attention_backend` must be `TRITON_MLA`.
- The draft config's `block_size` must equal `num_speculative_tokens`. Testing 4 means changing both.

Draft MoE backend: the model card and vLLM recipe set `"moe_backend":"triton"` for the draft. `draft5.env` does not. With Marlin inherited, an unquantized draft MoE falls back to auto selection, so it works but may pick a different kernel. Worth one A/B.

Draft length evidence:

| Source | Setup | Result |
|---|---|---|
| vLLM #77379 / #77850 | 4x B300, K=5 | MEASURED 3.74 tokens per step, 54.7% acceptance |
| SGLang #61523 (open) | 4x GB300, FP8 | MEASURED 124.9 to 201.7 tok/s at 1 stream (1.61x), 1.27x at 8, 1.19x at 32; block 4 beat the default by 2.6% |
| Lucebox, Ling 3.0 Flash | 1 Spark | MEASURED width 5: 50.75, width 4: 44.2, width 6: 45.9 tok/s |

Untested drafter options:

- `"num_speculative_tokens_per_batch_size":[[1,2,5],[3,8,3],[9,16,2]]` shortens drafts under load. The nemochonk recipe uses this idea with MTP. The option exists in this build; whether Ling DSpark accepts it alongside the block-size check is unverified.
- `"quantization":"nvfp4_weight_only"` in the speculative config quantizes a BF16 drafter's linear layers at load (vLLM `docs/features/quantization/online.md`). Not tested with Ling's drafter.
- spark-ergo MEASURED on its 1.1T model: non-causal draft attention, INT8 LM head and overlapping the shared expert with routed experts cut a step from 114.2 to 107.7 ms (-5.8%). Model-specific code; it needs porting. https://github.com/mjjjjaazing/spark-ergo/blob/main/experiments/2026-12-09-m23-decode-turbo/README.md

## 5. Network

- MEASURED, nemochonk turbo, 4 Sparks on switched 200G: `NCCL_PROTO=Simple NCCL_IB_QPS_PER_CONNECTION=4 NCCL_IB_PCI_RELAXED_ORDERING=1` with traffic class 106 cut a 2.75 MiB all-reduce from 2,273 to 866 us. All its patches together took 28K prefill from about 1,300 to 1,903 tok/s. `NCCL_IB_SPLIT_DATA_ON_QPS=1` made things worse. https://github.com/1890peachypeachy/nemochonk-flash-4x-dgx-spark-turbo
  - `launch.sh` sets none of the three. `net5.env` uses `NCCL_PROTO=^LL128`. These affect the large prefill messages that one-shot RoCE does not carry.
  - Contradiction: tonyd2wild's sweep on the same model found no NCCL setting much better than the default at small decode sizes. The two agree if this is treated as a prefill-only change.
- sparknet v0.9.4 is current; the build pins v0.6.0. v0.9.0 added DirectMesh for large collectives with a switched path (`ring4=0`), opt-in through `SPARKNET_ROCE_DIRECT_MESH_MB`. v0.9.3 made GPU reads 2.3-3.5x faster (CLAIMED in release notes). No end-to-end prefill result found. https://github.com/christopherowen/dgx-spark-networking
- MEASURED, GLM-5.4 on 4 Sparks: a one-shot all-reduce of 12 KiB took 13.4 us against 125.8 us for NCCL. This supports the `net5` arm. https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark

## 6. Prefill and scheduling for agents

- **CUDA graphs for prefill (flag).** SOURCE: this build uses breakable graphs for Ling and forces compile mode to none. `FULL_DECODE_ONLY` leaves prefill without graphs. Try `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'`. A GLM-5.3-Flash user on 3 Sparks measured 8% slower prefill with breakable graphs off. Caution: SGLang #59116 (open) reports prefill 22-163% slower than eager for Ling 3.2 with graphs on; that is an SGLang fallback path, not vLLM.
- **Token budget (flag).** `launch.sh` uses 2,048 against 4,096 in the tuned 3.2.
- **Starvation with drafts.** #76106 (open): speculative requests can starve waiting prefills on hybrid models when the block size equals the token budget, with 66 s and 312 s waits reported at 2,048. https://github.com/vllm-project/vllm/pull/76106
- **Wasted chunks.** #75865 (open, 42 lines in `scheduler.py`): a budget that is not a multiple of the cache block wastes part of each chunk; its example loses 43.8%. https://github.com/vllm-project/vllm/pull/75865
- **Cache hits with a drafter.** #54076 (open): a drafter with a different block size can produce zero prefix hits. Check the hit rate after enabling DSpark. https://github.com/vllm-project/vllm/pull/54076
- **Long prompts blocking other agents.** MEASURED, GLM-5.3-Flash on 3 Sparks: `VLLM_PREFILL_CADENCE=4`, `VLLM_PRIO_PREFILL=1` and `--scheduling-policy priority` kept other streams at 4.6-4.9 tok/s instead of 1.5-1.7 during a 100K prefill, and cut an interactive first token from 38.6 to 12.7 s. https://github.com/strusty/glm-5.3-flash-gx10/commit/d0d5cf2.patch
- **`--long-prefill-token-threshold`.** Same setup: 4,608 was about 16% faster than 2,304 on long prefill.
- **64K page kernel.** Same thread: +19-36% cold prefill, not interleaved, and another user nearly matched it on a 4K kernel. Host change, moderate evidence. https://forums.developer.nvidia.com/t/385075
- **Snapshot prefix cache.** #74749 (open, large) reuses decode state on the next turn. https://github.com/vllm-project/vllm/pull/74749

The GLM-5.3-Flash 3,121-3,540 tok/s prefill on 3 Sparks is a smaller model (320B). Its scheduler, kernel and network changes transfer; its rate does not.

## 7. Other engines

| Engine | Result | Verdict |
|---|---|---|
| SGLang | Cookbook covers Ling 3.3 with DSpark; verified on GB300, FP8 only; image includes arm64 | FP8 does not fit 4 Sparks. No evidence of NVFP4 at TP4 on GB10. SM121 bug #54910 still open |
| TensorFold, 2 Sparks | MEASURED Ling 3.2: 42.5-43.2 tok/s at 1, 62-74 at 8, 412-430 prefill at 128K | Slower than the tuned 3.2 |
| TensorFold, 3 Sparks (steppi) | MEASURED Ling 3.2 EXL3 3.4 bpw: 42.9 tok/s at 1, 89 at 8, about 600 prefill at 35K | Slower than the tuned 3.2 |
| TensorFold Ling 3.3 | PR #11920 open, TP2, no hardware result | Not ready |
| VeloEngine v0.9.0 | Lists Ling 3.2 Air (CLAIMED 167 tok/s), not Flash 3.2 or 3.3 | Not usable |
| kindling | EXLR8 weights for Ling 3.2 exist; no Ling engine support found | Watch |
| Apple M5 Ultra, TensorFold | MEASURED Ling 3.2 3 bpw with DFlash2: 95.3 tok/s, prefill 1,157-1,338 | Different hardware |

## 8. Beliefs to update

- The MLA fusion `pass_config` and torch.compile do nothing for Ling on this build. "Compile mode 0" is forced, not a handicap to remove.
- "b12x lacks SWIGLUSTEP" is true, but it affects only 8 of 68 MoE layers.
- FlashKDA is probably already on: `auto` selects it on GB10 when the extension loads. Recurrent state now defaults to FP32 (`mamba_ssm_cache_dtype: auto`), so the 133K looping seen with BF16 state may not return. Check the "Bailing V3 KDA prefill=" log line. Fallback: `--additional-config '{"kda_prefill_backend":"triton"}'`.
- The confidence head cannot be used for Ling in this vLLM build.
- NVFP4 KV: #77946 (open) reports blank answers above 32 GiB of KV on DGX Spark. Avoid.
- #76472 (open) suggests an 8,192 budget on GB10, measured only on Qwen3-4B. Weak evidence against the 4,096 finding.
- Expert parallel: LingSante measured 20.6 against 22.6 tok/s at 1 stream, which confirms it hurts decode on Sparks.

## 9. Host check

The nemochonk author reports that a GB10 can stick near 580 MHz, about 2.25x slower, until power is physically drained. Check `nvidia-smi --query-gpu=clocks.sm --format=csv` under load on all four nodes before comparing arms.

## 10. Not found

- Any published Ling 3.3 Flash result on DGX Spark.
- Any commit after dev872 that speeds up Ling (5 commits reviewed, none Ling-specific).
- Any second NVFP4 or any EXL3 quant of Ling 3.3 on Hugging Face.
- Speed discussion on the Ling 3.3 Hugging Face pages.
- Reddit threads with Ling Flash multi-Spark numbers. Two general searches returned none; Reddit was not searched directly.
- A Ling recipe in vonk-forge-recipes or the sojufx guide. I checked commit logs, not every file.
