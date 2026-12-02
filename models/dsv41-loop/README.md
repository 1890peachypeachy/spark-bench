# dsv41-loop — jasontitus/dsv41-loop-eval on our 4 Sparks

Upstream: https://github.com/jasontitus/dsv41-loop-eval @ `cc43112` (clone `~/recipe-db/dsv41-loop-eval`), release `v0.2.0-r5a300`.
What it is: a 35.4M-param recurrent-depth adapter (`R5-A@300`) that re-runs DeepSeek-V4.1-Flash-1017 layers 24-35 T times, + LoopCD contrast decoding.
Served through a zero-fork **vLLM** plugin (`dsv41_loop`). Eval = LiveCodeBench v6 (`smoke4` / `all33` / ...).

## Status (2026-12-02): BLOCKED on our Sparks — stock vLLM cannot hold the Engram tables on a 128 GB unified-memory node

| Check | Result | Evidence |
|---|---|---|
| Weights on fleet | OK, reused (no re-download) | `/var/tmp/models/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e10…` 48 shards / 475.3 GiB, per-file sizes == Hub `main` (50/50), sha256 VERIFIED 83/83 on all 4 nodes |
| vLLM + Ray + plugin install on aarch64/cu130 | OK after one fix | upstream `NODE_SETUP_SH` fails resolve (pytorch cu130 index shadows PyPI: `only requests==2.28.1 is available`). `UV_INDEX_STRATEGY=unsafe-best-match` fixes it. torch `2.14.0+cu130`, CUDA OK, `dsv41_loop` entry point registered on all 4 |
| Kit's required vLLM (>= 0.34.1rc1) | NOT obtainable as a release wheel on aarch64 | cu130 nightly index tops out at 0.34.0; generic nightly gives `0.35.0rc1.dev67+g65fc3e679` (installed on all 4, identical) |
| Serve with kit's Spark profile (`--engram-config '{"disk_offload":true}'`, util 0.80) | **FAILS at config validation, before any weight load** | `vllm/config/engram.py:169  raise ValueError("disk_offload requires a Qwen4Exp model on CUDA")`. Same on 0.34.0 and 0.35.0rc1.dev67. DeepSeek-V4.1 uses `engram_layer_ids`, not `ple_layer_ids` |
| Fallback `cpu_offload` | **Cannot fit** | per rank: 71.5 GiB non-Engram weights + 47.3 GiB Engram = **118.8 GiB** vs ~117 GiB free of 121 GiB unified (measured from safetensors headers: experts 275.7, other 10.4, engram 189.1 GiB) |

So the README's "Merged DGX Sparks" claim rests on a `disk_offload` mode for DeepSeek-V4.1 that does not exist in public vLLM. DESIGN.md's memory numbers were verified only on 96 GB RTX PRO 6000 / H100 NVL / H200. **No GPU weights were loaded and no speed/intelligence numbers exist.** Do not quote any.

## What WOULD make it run (pick one)
1. **Port Tony's Engram-on-disk patch** onto the 0.35 nightly: `~/recipe-db/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks/patch/{engram.py,weight_utils.py,apply_engram_patch.py}` (full-file overlays, 1411 + 1591 lines, pinned to his vLLM build) or ondigo-winder's patches 0001-0003 (`github.com/ondigo-winder/deepseek-v4_1-1017-4-gb10`, vLLM 0cbac6cd1, NVFP4 ckpt). Then Engram rows are read from the safetensors on NVMe per step. Real work: rebase against a moving nightly, GPU debug cycles, lane down for each. Also must re-verify `dsv41_loop` still binds on the patched build.
2. **8 Sparks** (TP8, ~59 GiB/rank with cpu_offload) — we have 4.
3. Wait for upstream vLLM to add DeepSeek-V4.1 `disk_offload`.
4. Port the loop adapter to our own engines (TensorFold/Pico/SGLang) — large; the adapter math is in `vllm_loop/DESIGN.md` §2.4.

## Fleet files here
- `dsv41loop.sh` — Mac-side driver: `stage | setup | status | ray-up | ray-down | sandbox-up | sandbox-down | run | tail`. Ray + NCCL pinned to fabric (10.73.0.x, `rocep1s0f1`, GID 3). Skips upstream's `snapshot_download` + 476 GB rsync (we hold verified weights; spark4 has ~287 GB free).
- `node_setup.upstream.sh` — upstream `NODE_SETUP_SH` heredoc, VERBATIM (needs `UV_INDEX_STRATEGY=unsafe-best-match` on aarch64).
- `fleet/cell.sh` — one grid cell on the head: serve flags/env verbatim from upstream `run_friend_eval` (vLLM block) + speed probe + LCB.
- `fleet/speed_probe.py` — single-stream decode, prefill@1.5k/6k/12k, C4 aggregate (stdlib).
- `overlay/bench_data/lcb_eval.py` — **security patch**: upstream sandboxes model-written code only on macOS (`sandbox-exec`); on Linux it runs UNCONFINED. Patched `_run` sends it to a long-lived `docker run --network none --read-only --cap-drop ALL --user $(id -u) --memory 2g --pids-limit 512` container via `docker exec … timeout -s KILL`. Verified: network unreachable, rootfs + mount read-only, infinite loop killed in ~3 s, positive control 4/4 (lookup-table solutions pass, ~4.5 s per 43-test problem vs the grader's 12 s deadline — watch for deadline bias under load).

State on nodes: `/var/tmp/dsv41-loop/{kit,_old}` (venv ~per node; rollback freeze `_old/freeze-vllm0.34.0.txt`). Lane `glm53-vince` was parked 07:32-~07:50 PT for the attempt and restored with `spark-lane up glm53-vince`.
