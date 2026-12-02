# HANDOFF: dsv41-loop-eval on our 4 DGX Sparks (2026-12-02)

## TL;DR
Goal: test jasontitus/dsv41-loop-eval (looped-reasoning adapter R5-A@300 for DeepSeek-V4.1-Flash-1017, served by vLLM + a plugin) for speed and intelligence on our 4 Sparks.
Result: NOT RUN. Blocked before any weights loaded. There are NO speed or intelligence numbers. Do not quote any.
Blocker: stock vLLM rejects the kit's Spark config (`--engram-config '{"disk_offload":true}'`) for DeepSeek-V4.1, and the fallback (`cpu_offload`) does not fit in 121 GiB unified memory.
Current state: `:8888` is back on lane `glm53-vince` (verified, chat canary PASS). Nothing of ours is running for this experiment.

## Links / ids
- Upstream: https://github.com/jasontitus/dsv41-loop-eval  (tested at commit cc43112; release v0.2.0-r5a300)
- Local clone: ~/recipe-db/dsv41-loop-eval
- Our work: ~/recipe-db/spark-bench/models/dsv41-loop/  (commit befa2e6 + this file; NOT pushed, branch is ahead 14 / behind 7 of origin)
- Release kit extracted at: ~/recipe-db/_dl/dsv41-loop-release/x/dsv41-loop-friend-eval-kit (adapters + 45 MB problems jsonl; sha256 of tarball 0ddb837f...e0a3)
- GBrain facts: #109385 (parking notice, superseded), #109386 (result). Entity: projects/dgx-spark
- Skill reference: dgx-spark-foreign-recipe-porting -> references/vllm-engram-disk-offload-gate-and-eval-kit-audit.md

## What the kit is
A 35.4M-param recurrent-depth adapter. It re-runs layers 24-35 of DeepSeek-V4.1-Flash-1017 T times (T=1 is stock), plus optional LoopCD contrast decoding (omega 0.3). Zero-fork vLLM plugin `dsv41_loop`, configured by env vars: DSV41_LOOP_DIR, DSV41_LOOP_DEPTH, DSV41_LOOP_CD_OMEGA, DSV41_LOOP_CD_REF=prev. Needs `--enforce-eager --no-swa-bounded-replay`. Eval = LiveCodeBench v6 subsets (smoke4 = 4 problems, all33). Author's claim on the Mac path: R5-A+LoopCD 25/33 (75.8%) at 1.75-bpw. That is the author's number, on a different quant and engine, unreproduced here.

## What I verified (evidence, all on our hardware)
1. Weights already on all 4 nodes: /var/tmp/models/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170 (48 shards, 475.3 GiB). Per-file sizes match Hub main (50/50). VERIFIED.txt says 83/83 sha256 OK. config arch DeepseekV41ForCausalLM, fp8.
   Note: HF API `lfs.oid` hashes are NOT blob filenames here; compare sizes, do not conclude "missing" from oid mismatch.
2. Nodes: CUDA 13.0, fabric 10.73.0.1-4 (users spark/spark2/spark3/spark4), rocep1s0f1 ACTIVE, ~117 GiB free when idle and headless. spark4 disk is tight (287 GB free).
3. Install works after one fix. Upstream NODE_SETUP_SH fails on aarch64: uv resolves `requests==2.28.1` from the pytorch cu130 index ("No solution found"). Fix: env `UV_INDEX_STRATEGY=unsafe-best-match`.
   Installed on all 4 (identical): vllm 0.35.0rc1.dev67+g65fc3e679, torch 2.14.0+cu130, ray 2.60.1, flashinfer 0.7.6, plugin `dsv41_loop` registered. (The cu130 nightly index tops out at vllm 0.34.0; the kit asks for >=0.34.1rc1, so I took the generic nightly.)
4. THE BLOCKER, reproduced on vllm 0.34.0 and 0.35.0rc1.dev67:
   `pydantic ValidationError ... Value error, disk_offload requires a Qwen4Exp model on CUDA`
   Source: <venv>/lib/python3.12/site-packages/vllm/config/engram.py line ~169. `verify_model_config` allows disk_offload only when the model's engram field is `ple_layer_ids` (Qwen4Exp). DeepseekV41ForCausalLM uses `engram_layer_ids`. Fails at VllmConfig creation, before weights load. GPUs untouched.
5. Memory arithmetic (from safetensors headers): experts 275.7 GiB, other 10.4, engram 189.1, total 475.2. Per rank at TP4: 71.5 + 47.3 = 118.8 GiB vs ~117 free. `cpu_offload` cannot fit. The kit's DESIGN.md verified its memory numbers only on 96 GB RTX PRO 6000 / H100 NVL / H200.
6. Security finding: upstream bench_data/lcb_eval.py runs model-written code with NO sandbox on Linux (it only wraps `sandbox-exec` on macOS). I patched `_run()` to use a locked-down container (see below). Tested: network unreachable, rootfs and bind mount read-only, infinite loop killed in ~3 s, positive control 4/4 (lookup-table solutions pass). Each 43-test problem takes ~4.5 s to grade vs the grader's 12 s deadline, so watch for deadline bias under load.

## What I tried, in order (copy/paste)
All from the Mac mini. State lives in /var/tmp/dsv41-loop on each node. Driver: ~/recipe-db/spark-bench/models/dsv41-loop/dsv41loop.sh

```bash
cd ~/recipe-db/spark-bench/models/dsv41-loop
./dsv41loop.sh stage        # Mac -> spark3 -> fabric fan-out of the small kit (178 MB) to /var/tmp/dsv41-loop/kit on all 4. No weights moved.
./dsv41loop.sh setup        # detached node setup on all 4 (uses UV_INDEX_STRATEGY=unsafe-best-match); takes ~3-5 min
./dsv41loop.sh status
./dsv41loop.sh sandbox-up   # lcb-sandbox container on spark3 (network none, read-only, cap-drop ALL)
```
Then I parked the live lane, started Ray, and tried one cell:
```bash
spark-lane down glm53-vince          # ALWAYS record why in GBrain first; restore with: spark-lane up glm53-vince
./dsv41loop.sh ray-up                # head spark3 10.73.0.3:6379, workers over the fabric; ray status showed 4.0 GPU
./dsv41loop.sh run 1 0.0 T1 smoke4   # fleet/cell.sh on spark3; died instantly with the disk_offload ValueError
./dsv41loop.sh ray-down
spark-lane up glm53-vince            # restored, ~165 s to healthy, PASS
```
Manual vLLM upgrade attempt (all 4 nodes, same result):
```bash
cd /var/tmp/dsv41-loop/kit && . .venv/bin/activate && export UV_INDEX_STRATEGY=unsafe-best-match PATH=$HOME/.local/bin:$PATH
uv pip install --prerelease=allow -U vllm --extra-index-url https://wheels.vllm.ai/nightly
```
Serve line used (verbatim from upstream run_friend_eval vLLM block, cc43112; the only fleet additions are fabric env + HF_HUB_OFFLINE): see fleet/cell.sh. Key flags: `--tensor-parallel-size 4 --distributed-executor-backend ray --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --kv-cache-dtype fp8_ds_mla --engram-config '{"disk_offload":true}' --max-model-len 36864 --max-num-seqs 12 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.80 --enforce-eager --no-swa-bounded-replay --trust-remote-code --language-model-only`, env DSV41_LOOP_DIR=.../adapters/r5a-000300 DSV41_LOOP_DEPTH=<T> DSV41_LOOP_CD_OMEGA=<0|0.3> DSV41_LOOP_CD_REF=prev.

## Sandbox patch (security, keep it)
bench_data/lcb_eval.py `_run()` -> when env `LCB_DOCKER_SANDBOX=<container>` is set on Linux, run candidates via `docker exec -i <c> timeout -s KILL <t> python ...`. Container (see `dsv41loop.sh sandbox-up`): `--network none --read-only --cap-drop ALL --security-opt no-new-privileges --user $(id -u):$(id -g) --memory 2g --pids-limit 512 --cpus 2 --tmpfs /tmp`, host dir /var/tmp/dsv41-loop/sbx mounted read-only at the SAME path; grader sets TMPDIR to that dir. Patched file: overlay/bench_data/lcb_eval.py. `--user` is required (with caps dropped, root cannot read 0600 files owned by another uid). Do not use per-case `docker run`: startup time blows the 12 s deadline.

## Not tried (the real next steps)
A. Port a community Engram-on-disk patch onto the vLLM nightly. NOT attempted; I do not know if it applies.
   - tonyd2wild: ~/recipe-db/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks/patch/{engram.py (1411 lines), weight_utils.py (1591), apply_engram_patch.py, test_engram_disk.py, verify_diffs.sh}. Full-file overlays pinned to HIS vLLM build (his README names vllm PR #59689 for a related fix); needs rebasing onto 0.35.0rc1.dev67 or a pin to his build. Also see his image `vllm-dsv41:exl3b-roce` and runs/2026-10-17-1017/.
   - ondigo-winder: github.com/ondigo-winder/deepseek-v4_1-1017-4-gb10, patches 0001-0003 (Engram tables memory-mapped from NVMe, 64 threads), vLLM 0cbac6cd1305f710e12193596b27488397bcb205, but built for the NVIDIA NVFP4 checkpoint (different weights than ours) and a switchless ring. Measured there: ~32 tok/s decode, 3.7k tok/s prefill at 8K (niklaslenz.com v2 page). Unverified by us.
   - After patching: re-check that all 4 ranks log `dsv41_loop: bound weights on tp_rank=` and that depth=1 matches stock output.
B. Prefer a pinned vLLM that already contains the patch, to avoid chasing a moving nightly.
C. Alternative test without vLLM: kit's Mac path (sushi, beamster STQ-1.75bpw, ~330 GiB SSD). Not our fp8 setup, so it measures a different thing.
D. Baseline to compare against: our existing lanes `dsv41-pico` / `dsv41-pico-max` already serve this model with Engram on NVMe. A fair A/B needs the same prompts, greedy, same harness. T1 stock vs T2 loop vs T2+LoopCD(0.3), smoke4 first, then all33. Use the speed probe (fleet/speed_probe.py).

## Gotchas learned
- Park the lane only after the config validates. Cheap pre-check, no downtime: `grep -n disk_offload <venv>/lib/python3.12/site-packages/vllm/config/engram.py`.
- macOS bash 3.2 has no associative arrays (`declare -A` -> "unbound variable"). Driver uses a `case` function.
- `ssh host 'cmd &'` hangs until the job closes its fds. Use `timeout 40 ssh -n ... > log 2>&1 < /dev/null &`; exit 124 means launched.
- A parallel `&&` install chain failed silently on two nodes (missing `_old` dir) and left a mixed-version cluster. Always verify identical versions on all 4.
- Mac cannot route to 10.73.0.x; run fan-out from spark3.
- sparkDash/`spark-lane` read `:8888`; served name is GLM-5.3-Flash-EXL3 for every lane, a label only.
- Upstream's own scripts download 476 GB and rsync it per node (`snapshot_download`, rsync). I skipped both; do not run upstream run_sparks_vllm_cluster.sh as is.

## Cleanup / leftovers
/var/tmp/dsv41-loop on each node: spark1 21G, spark2 11G, spark3 17G, spark4 11G (venvs). Rollback freeze (vllm 0.34.0) at /var/tmp/dsv41-loop/_old/freeze-vllm0.34.0.txt (confirmed on spark1 and spark2; not checked on spark3/spark4). lcb-sandbox container removed. No running processes. Archive before deleting (`mv` to a backups dir).
