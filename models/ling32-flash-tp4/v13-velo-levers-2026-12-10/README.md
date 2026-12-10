# Ling-3.2-flash NVFP4 TP4 — v13 lever test (veloGB10-inspired), 2026-12-10

Incumbent: v12c-sparknet (`launch-hermes-v12.sh`, image `ling32-vllm:v12-sparknet`, vLLM 0.34.0rc1.dev1163+geff4de9be).
Source of the ideas: [sf-stav/veloGB10](https://github.com/sf-stav/veloGB10) `docs/usage-guides/LING_32_AIR_SETUP.md` @ 78501b9
(their engine is a separate Rust/CUDA stack and runs Ling-3.2-**Air**; only the ideas were ported to vLLM).

**Verdict: no winner. Nothing promoted. Production stays v12c.**

## Arms (one delta each vs v12c, isolated port :8899, ctl at start + ctl2 at end)

| arm | delta | outcome |
|---|---|---|
| ctl / ctl2 | none | controls agree within ~1–4% |
| dcp4 | `--decode-context-parallel-size 4` (≈ veloGB10 Helix MLA KV sharding) | **BOOT FAIL** at CUDA-graph capture |
| dcp2 | `--decode-context-parallel-size 2` | killed; same code path as dcp4 |
| mb2048 | `MAX_BATCHED=2048` (≈ veloGB10 sarathi chunking) | tradeoff, not promoted |
| suffix | `MTP=0` + `--speculative-config {"method":"suffix"}` (≈ veloGB10 suffix drafter) | rejected |

## Results

```
arm    | KV tok    | gates | c1    | acc  | pf16k  | warm16k | c4    | c8    | c16   | edit  | dec32k | dec80k | dec128k | pf128k | needle | stall_gap
ctl    | 1,501,697 | ok/ok | 48.04 | 2.47 | 1685.6 | 0.51 | 97.9  | 138.9 | 188.3 | 50.68 | 34.75 | 31.55 | 28.92 | 1434.1 | YYY | 2.021
ctl2   | 1,493,590 | ok/ok | 48.49 | 2.50 | 1726.8 | 0.53 | 99.8  | 140.0 | 186.2 | 50.87 | 36.36 | 31.08 | 27.75 | 1440.4 | YYY | 2.03
mb2048 | 1,445,845 | ok/ok | 48.06 | 2.48 | 1622.6 | 0.48 | 102.6 | 133.9 | 175.7 | 51.17 | 36.49 | 31.54 | 29.46 | 1287.4 | YYY | 1.252
suffix | 1,466,287 | ok/ok | 23.40 | 1.43 | 1706.2 | 0.45 | 45.3  | 76.4  | 109.7 | 85.84 | 15.39 | 14.31 | 14.01 | 1465.1 | YYY | 2.189
```
Columns: c1 = mean single-stream decode tok/s (hc_bench 4 prompts); acc = tokens/step; pf16k = cold prefill tok/s at 18.8K;
cN = aggregate tok/s at N streams; edit = decode tok/s rewriting a 6K-token module (suffix-friendly); decNk = single-stream
decode at N-K context (warm prefix); pf128k = cold prefill tok/s at 137K; needle = passphrase recall at 32K/80K/128K;
stall_gap = worst decode freeze (s) for 4 decoding streams while a 33K cold prefill lands.

## Findings

1. **DCP is blocked on this stack with MTP.** On CUDA, vLLM's Triton MLA backend sets
   `supports_dcp_with_varlen=False` and `supports_non_causal_multi_token_dcp` is validated only on ROCm gfx942, so with
   DCP>1 `reorder_batch_threshold` collapses to 1 and MTP's 3-token verify trips
   `assert m.max_query_len <= self.reorder_batch_threshold` in `mla_attention.py:2733` during graph capture
   (`results/dcp4/boot-failure-excerpt.log`). DCP without MTP caps decode near the no-MTP rate (~20 tok/s), below
   v12c even at 128K (28–29 tok/s). Revisit only if upstream adds CUDA DCP spec-verify support.
2. **MAX_BATCHED=2048 cuts the decode stall 38% (2.02 → 1.25 s) but costs ~10% cold prefill (1437 → 1287 tok/s at 137K)
   and ~6% at C16.** Our agents' dominant latency is cold big-context prefill, so not promoted. Option if Victor
   prioritises smooth multi-agent streaming over cold-TTFT.
3. **Suffix decoding: +69% on copy-heavy edits (85.8 vs 50.7 tok/s) but −51% general decode and −50% long-context
   decode.** vLLM takes a single speculative method, so it cannot stack with MTP. Rejected.
4. Long-context decode baseline captured for the first time: 48 (short) → 35 (32K) → 31 (80K) → 28–29 (128K) tok/s.
   Needle recall passed at all depths in every arm.

## Reproduce

Copy `launch-exp.sh` + `exp/` into each node's `~/recipe-db/Ling-3.2-flash-NVFP4-4x-DGX-Spark/`, then on spark3:
`tmux new -d -s v13 "bash ~/ling32-v13/run_arms.sh ctl <arms...> ctl2"` (with `hc_bench.py` from the Tuned repo and
`lc_bench.py` in `~/ling32-v13/`). The runner releases the production lane, runs each arm on :8899, then restores
v12c on :8888 unless `~/ling32-v13/NO_RESTORE` exists. `python3 compare.py results` builds the table.
