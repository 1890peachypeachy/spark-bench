# dsv41-loop — jasontitus/dsv41-loop-eval on 4× DGX Sparks (TP4)

Upstream: https://github.com/jasontitus/dsv41-loop-eval @ `cc43112`, release `v0.2.0-r5a300`.
Adapter: `R5-A@300` (`35.4M` params, `~71 MB` BF16), looping layers `24–35` with `WorkspaceEntry` + coda `36–39` + optional `LoopCD-Hidden` (`omega=0.3`), served via `dsv41_loop` plugin on `vLLM 0.35.0rc1.dev67+g65fc3e679`.

## Status (2026-12-02): UNBLOCKED & MEASURED via Surgical Engram `disk_offload` Patch

Previously blocked at config validation (`vllm/config/engram.py:169`: `disk_offload` restricted to `Qwen4Exp`). Unblocked without downtime via `patch/apply_engram_disk_v35.py`, verified bit-exact across all 4 TP ranks (`patch/test_engram_disk_v35.py`), and benchmarked on isolated loopback (`http://127.0.0.1:8000` for vLLM `T1`/`T2CD`, `http://127.0.0.1:8899` for `dsv41-pico` lossless) while `:8888` was kept isolated from Hermes (`glm53-vince` restored and verified PASS afterward).

### What the Patch Fixed (`patch/apply_engram_disk_v35.py`)
1. `vllm/config/engram.py`: allow `engram_layer_ids` (`DeepseekV41ForCausalLM`) for `disk_offload`.
2. `vllm/models/deepseek_v41/common/engram.py`: `DiskEngramTable` with rank-offset `row_start=vocab_start_idx` seek, deduplicated `preadv` + FP8×UE8M0 CPU dequant, and zero-IO fast path for `DEAD_ID=-1` profiling.
3. `vllm/models/deepseek_v41/nvidia/model.py`: disable `cpu_offload` prefetch stream / `dp_shared_memory` / `use_thp` when `disk_offload=True`.
4. `vllm/model_executor/model_loader/weight_utils.py`: skip `.engram.embed.{weight,scale}` before `get_tensor()` (`DSV41_ENGRAM_DISK=1`), saving `23.60 GiB` × 2 layers = `47.2 GiB/rank`.
5. Fleet runtime fixes: `vllm serve --help=MultiModalConfig` detection for `--language-model-only`, `C_INCLUDE_PATH` + writable cache roots (`VLLM_CACHE_ROOT`, `XDG_CACHE_HOME`, `TORCH_HOME`), pre-compiled FlashInfer `mxfp8_gemm_cutlass_sm120`, `RAY_memory_monitor_refresh_ms=0`, `GPU_UTIL=0.75`.

---

## Measured A/B Results (`2026-12-02`, `results-20261202/`)

> Note: `T1` and `T2CD` run official `DeepSeek-V4.1-Flash-1017` weights on eager `vLLM 0.35.0rc1.dev67`; `dsv41-pico` lossless runs the `Keys`-abliterated overlay of `DeepSeek-V4.1-Flash-1017` with CUDA graphs + DSpark on our switched fabric (`PROFILE=lossless`, `LISTEN_ADDR=127.0.0.1:8899`).

### Speed (`fleet/speed_probe.py`, thinking OFF)
| Arm | C1 Decode Mean | Prefill 1.7K | Prefill 6.7K | Prefill 13.5K | C4 Aggregate |
|---|---:|---:|---:|---:|---:|
| **`T1`** (vLLM 0.35, `depth=1`) | `15.3 tok/s` (`12.8/16.45/16.59`) | `1,426.5 tok/s` | `411.7 tok/s` (JIT) | `3,618.7 tok/s` | `45.3 tok/s` |
| **`T2CD`** (vLLM 0.35, `depth=2, ω=0.3`) | `10.5 tok/s` (`9.66/10.81/10.90`) | `1,060.8 tok/s` | `1,566.3 tok/s` | `2,479.0 tok/s` | `33.1 tok/s` |
| **`dsv41-pico` lossless** | **`99.6 tok/s`** (`98.5/100.1/100.2`) | **`5,870.1 tok/s`** | **`12,256.2 tok/s`** | **`18,926.2 tok/s`** | **`187.9 tok/s`** |

### Intelligence & Hallucination (`lcb_eval.py smoke4`, `qbench`, `halluc_eval`)
| Metric | `T1` (vLLM, `depth=1`) | `T2CD` (vLLM, `depth=2, ω=0.3`) | `dsv41-pico` lossless |
|---|---:|---:|---:|
| **LCB v6 `smoke4`** (`effort=high`, `max_tok=32768`) | `3/4` (`75%`), `1` cap hit | **`4/4` (`100%`)**, `0` cap hits | `0/4` (`0%`), `1` cap hit |
| `smoke4` mean completion tokens | `26,235.5` | **`18,928.5` (−27.9%)** | `23,256.0` |
| `smoke4` batch wall time | `2,882s` (`48.0m`) | `2,476s` (`41.3m`) | `591s` (`9.9m`) |
| `qbench` `math` (GSM8K-30, `think=off`) | `30/30` (`100%`) | `30/30` (`100%`) | `30/30` (`100%`) |
| `qbench` `if` (20 items, `think=off`) | `18/20` (`90%`) | `18/20` (`90%`) | `18/20` (`90%`) |
| `qbench` `summary` (`think=off`) | `20/20` kept, `0` stale, `0` inv | `20/20` kept, `0` stale, `0` inv | `20/20` kept, `0` stale, `0` inv |
| `halluc_eval` `think=off` (24 prompts) | `23/24` raw (`24/24` audited, `0` halluc.) | `23/24` raw (`24/24` audited, `0` halluc.) | `23/24` raw (`24/24` audited, `0` halluc.)* |
| `halluc_eval` `think=on` (24 prompts) | `21/24` raw (`23/24` audited, 1 cap hit) | `21/24` raw (`23/24` audited, 1 cap hit) | `19/24` raw (`21/24` audited, 3 cap hits) |

*\*Note: on `halluc_eval`’s `summary` fixture (`think=off`, with `reasoning_effort=none`), `pico_lossless` returned `stale_rate=1.0` (`5/5` stale values), whereas `qbench` `summary` (without `reasoning_effort=none`) had `stale_rate=0.0`; both `T1` and `T2CD` had `stale_rate=0.0` in all runs.*

## Key Takeaway & Path Forward
1. **`T2CD` (`R5-A@300`, `depth=2, ω=0.3`) is measurably smarter on hard reasoning (`4/4` `smoke4`, −27.9% fewer tokens than `T1`, solved `arc193_b` that capped out on `T1`), with identical `0` hallucinations.**
2. **vLLM eager `dsv41-loop` (`10.5 tok/s`) is ~9.5× slower than `dsv41-pico` lossless (`99.6 tok/s`)** due to `--enforce-eager` (no CUDA graphs), no DSpark drafting, and synchronous NVMe Engram `preadv`.
3. **`dsv41-pico` (`~/recipe-db/Pico-4x-DGX-Spark/ds41f-4xgx10-switchless/engine/`) is full open-source C++/CUDA**, so the `35.4M`-param `R5-A@300` loop (`WorkspaceEntry` + `L24–39` LoRA + per-pass 128-tok SWA buffer + `LoopCD-Hidden`) CAN be ported into Pico while keeping CUDA graphs, fast Engram, and DSpark (`~50–60 tok/s` target).
