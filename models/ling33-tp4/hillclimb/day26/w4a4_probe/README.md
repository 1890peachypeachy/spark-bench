# Ling-3.3-flash NVFP4 W4A4 Probe (Track 1: Prefill -> 2,000-2,500+ tok/s)

Prepared read-only while `ling-sweep-night26.service` runs. **Do not launch until the sweep finishes.**

## Verdict
**GO (conditional on calibration + runtime smoke).**
- `B12xExperts` supports `(kNvfp4Static, kNvfp4Dynamic)` with `input_scales_static=True` on SM121 (`b12x.py:49,131,716-726,772-778`).
- `b12x.moe.fused_moe.plan_weights(quant_modes="nvfp4", source_format="modelopt_nvfp4", activation="silu", num_experts=512, hidden_size=4096, intermediate_size=320, w13_layout="w13")` returns `PLAN_OK`.
- Layers 64–71 (`SWIGLUSTEP`, `expert_swiglu_limit_list=10`) are unsupported by B12x (`b12x.py:781-787`) and stay on `W4A16_NVFP4` via Humming (`oracle_nvfp4_w4a4.py`).
- All 104,448 `input_scale` tensors in `/var/tmp/models/Ling-3.3-flash-NVFP4/experts-*.safetensors` are `1.0` placeholders (verified on layers 4, 15, 32, 63, 64, 71). Static calibration is **mandatory** before running W4A4.
- We inject calibrated scales (~418 KB `input_scales.pt`) inside `ModelOptNvFp4FusedMoE.process_weights_after_loading` instead of rewriting 272 GB of shards.

## Files
- `calibrate_w4a4_scales.py` — `patch`, `drive`, `merge` subcommands.
- `exp_w4a4_calib.env` — Humming calibration run (no draft, records `w13_amax` + per-expert `w2_amax`).
- `exp_w4a4_b12x.env` — B12x W4A4 (60 SiLU) + Humming W4A16 (8 SWIGLUSTEP) + SparkNet v0.9.3 `DirectMesh=256 MiB`, `BATCH=6656`.

## Known Gotchas Before Running
1. **Flush boundary on `drive`:** `LING33_CALIB_FLUSH_EVERY=8` flushes every 8 MoE forward calls on each layer; send a multiple of 8 prompts (default `64` prompts × `~2048` tok ≈ `131K` tokens, ~75s of prefill + ~10 min boot).
2. **Mount deduplication:** `exp_w4a4_calib.env` and `exp_w4a4_b12x.env` strip any inherited `fp8.py`, `oracle/nvfp4.py`, or `modelopt.py` entry from `MOUNTS` (and `SPARKNET_ROCE_DIRECT_MESH_MB` from `ENVS`) before appending the probe overlays so Docker never hits duplicate `-v` destinations.
3. **DirectMesh sizing:** `SPARKNET_ROCE_DIRECT_MESH_MB=64` forces `9/11/12` chunk round-trips per eager prefill all-reduce at `BATCH=5376/6656/8192`. `MB=256` cuts this to `3` chunks (`+192 MiB/rank` UMA RAM).
4. **Uniform `w13_input_scale`:** required to satisfy `can_share_input()` (`_impl.py:599-619`) so FC1 quantizes activations 1× per token instead of 8×.
5. **Fallback:** if `B12xExperts` hits a kernel/tile issue at `I=320` on GPU, `VLLM_CUTLASS` (`CutlassExpertsFp4`) also declares `(kNvfp4Static, kNvfp4Dynamic)` support on SM121 (`cutlass_moe.py:721-738`) and supports `SWIGLUSTEP` (`cutlass_moe.py:665-670`).

## Run Sequence (AFTER `ling-sweep-night26.service` finishes)
```bash
# 1. Sync probe dir & generate patched overlays on all 4 ranks (over RoCE 10.73.0.x)
scp -r /Users/agent/recipe-db/spark-bench/models/ling33-tp4/hillclimb/day26/w4a4_probe spark3:~/ling33/day26/
ssh spark3 'cp ~/ling33/day26/w4a4_probe/exp_w4a4_*.env ~/ling33/kit/exp/'
ssh spark3 'for r in "local" spark@10.73.0.1 spark2@10.73.0.2 spark4@10.73.0.4; do
  if [ "$r" = "local" ]; then python3 ~/ling33/day26/w4a4_probe/calibrate_w4a4_scales.py patch
  else scp -r ~/ling33/day26/w4a4_probe "$r:/tmp/" && ssh "$r" "python3 /tmp/w4a4_probe/calibrate_w4a4_scales.py patch"; fi
done'

# 2. Boot calibration arm (Humming, no draft), drive corpus, merge scales, fan out via RoCE
#    (uses existing stop/launch helper; takes ~15 min total including boot)
ssh spark3 'python3 ~/ling33/day26/w4a4_probe/calibrate_w4a4_scales.py drive --num-prompts 64 --seq-chars 8192 --max-tokens 4'
ssh spark3 'python3 ~/ling33/day26/w4a4_probe/calibrate_w4a4_scales.py merge'
ssh spark3 'for r in spark@10.73.0.1 spark2@10.73.0.2 spark4@10.73.0.4; do
  ssh "$r" "mkdir -p /var/tmp/ling33-cache/ling33-w4a4"
  scp /var/tmp/ling33-cache/ling33-w4a4/input_scales.pt "$r:/var/tmp/ling33-cache/ling33-w4a4/"
done'

# 3. Boot exp_w4a4_b12x and run quality_check.py + hc26.py (compare PF16K, C1, C16, QC vs d26k5_il5_opt1)
#    Also A/B LING33_W4A4_UNIFORM_A2=1 and LING33_W4A4_SILU=0 (isolates DirectMesh=256 + Humming).
```
