# Ledger miss, c28_b7168, 2026-12-27 (offline investigation)

## Answer first: could this affect production opt1?
**It could. I cannot rule it out, and I see no good evidence that it is specific to batch 7168.**
Confidence is low to moderate: the cause is not established and no model request was made.
opt1 shares the engine code, hybrid cache, CSA selection and drafter settings with the arm that missed.
One miss on a synthetic lookup is not by itself a reason to change production.

## Ranked causes
1. **A close call tipped by run-to-run numeric variation (most likely, not proven).**
   - Requests 5 and 6 were the same text, hit the same 26,880 tokens and ran the same shapes
     (351 prefill tokens, then two decode steps): `ledger-window-rank0.txt`.
   - Temperature 0 does not reproduce across boots: in `c1_t0` the draft accept counts differ for 12/12 prompts
     between `c28_a` and `c28_a2`, which have identical configs (`compare_arms.out`).
     Caveat: separate boots can pick different kernels, so this does not show variation within one boot.
   - Possible amplifier: CSA keeps only the top 2048 tokens (512 blocks of 4) out of ~27k per query
     (`csa1225.py:739-752`, model `index_topk=2048`, ratio 4). A tiny score change at the cut swaps whole blocks.
   - The source of any variation is not identified. The selection kernel itself breaks ties by block order
     (`vllm/models/bailing_v3/nvidia/ops/csa_decode.py`, `_emit_csa_row`).
2. **The 7168 arm was asked about a different, possibly harder, document.** This is a confound, not a mechanism.
   `bench28.py` `ledger()` seeds the document with `random.Random(f"{ARM}-ledger")`, so every arm got different
   lines and positions. The controls' 0 misses are not a matched comparison. `Kestrel` appears on one line only
   (locker 3's final line), so the wrong answer means that line was picked up for locker 7.
3. **The mid-chunk checkpoint path lowers the margin (possible only together with 1).**
   - At 7168 the cold request ran 21504 -> 27231, so the 26880 state was exported mid-chunk
     (`scheduler.py:688-701`, `single_type_kv_cache_manager.py:2703-2759`,
     `bailing_linear_attn.py:177-204`). In the 5376 arms 26880 is a chunk end, so their ledger never used it.
   - It cannot alone explain 5 right and 6 wrong: both restored the same saved state.
   - It is not exclusive to 7168. At 5376, any prompt whose last 1792 boundary is not a multiple of 5376
     takes it too.
4. **Stale state read from a newly allocated block or slot (least likely; reading cannot exclude it).**
   Requests 5 and 6 can get different physical blocks. The paths read look right: the pre-copy takes block 14's
   state into block 15 (`mamba_utils.py:517-566`, `mamba_hybrid.py` `add_request`), the state is cleared only
   for new sequences (`bailing_linear_attn.py:97-123`), and the CSA raw ring carries nothing over because 26880
   is a multiple of 4 (`csa1225.py:253-267`, `713-716`). KV usage fell from 7.4% to 5.8% at request 6; the
   `csa128` and `prob` controls show the same drop with correct answers, so it is not a clue.

## Ruled out, or nearly
- **Harness:** 6 sent, 6 finished, 0 preemptions, the full reply is checked, and the engine log shows no other
  requests in the window.
- **DSpark accepting a wrong token:** the name's first token is sampled from the target's prefill output, before
  any draft. This assumes the reply starts with the name, as the recorded text `Kestrel` suggests.
- **Wrong batch shape on request 6:** same as requests 2-5.
- **Upstream fix after dev872 (999a4e760, 2026-12-25):** none found for these paths. Commits to 2026-12-27 touching
  core, worker, attention, mamba, MoE were listed; the one mamba change (60d790863) is ReplaySSM only.
  Related: vLLM #70726 (KDA checkpoint split changed greedy tokens on v0.32.0, not reproduced on main),
  open PRs #74486 (needs prefill chunk alignment > 1) and #72450 (drafter with a smaller cache block; I did not
  check the DSpark block size). Searches were keyword searches, not exhaustive.

## Test counts
- Model requests in this investigation: **0**. GPU use: 0. Kernel unit tests: 0 (Triton needs a GPU).
- Recorded answers with a cache hit: controls 61 asks, 0 wrong (`c28_a` 13, its needle261k returned HTTP 400;
  `a2`, `csa128`, `prob` 16 each). `b7168` 16 asks, 1 wrong.
- Temperature-0 comparison: 12 prompts x 10 arm pairs, all differ.
- `probe.py`: self-tested against a local stub (normal run, and it stops on foreign traffic). Its `end`
  document is byte-identical to the harness's apart from the time salt.

## Live probe (ready, NOT run)
The head-to-head in w6:pG had not reported Ling restored (it was waiting on a download), so nothing was sent.
    scp probe.py spark3:/tmp/ && ssh spark3 'python3 /tmp/probe.py http://127.0.0.1:8899 /tmp/probe.json'
About 3-4 minutes, 300 s cap. It tests opt1 as it is, with no outage.

| Result | Reading |
|---|---|
| Identical warm logprobs, all correct, large margin | opt1 is repeatable on this document; cause 1 loses weight |
| Warm logprobs vary | run-to-run variation confirmed within one boot |
| Small margin on `end` and on fresh salts | hard document, causes 1 and 2 |
| `mid` wrong or lower margin than its fresh salts, `end` fine | mid-chunk checkpoint, cause 3 |
| Warm differs from fresh only after other questions | state reuse, cause 4 |

The probe cannot force a cold run of the same text (that would need a cache reset), so cold is a fresh salt.

## Smallest A/B for 7168 (needs an outage; do not run without approval)
- Arms: opt1 at 5376 and 7168, same boot procedure, **the same fixed documents in both** (seed by document
  number, never by arm name).
- First look, ~30 documents, compare the answer-token margin pairwise, 3 warm repeats each, with one fresh salt.
  About 10 minutes of requests per arm. This is a screen, not a proof.
- Miss rate, independent unit = document: ~100 documents per arm to tell 10% from 1%; ~525 per arm to tell
  2% from 0.2% (two-sided 5%, 80% power). At ~17 s per document that is ~0.5 h and ~2.5 h per arm.
- Run each arm's set on two boots, because boot-to-boot variation is as large as anything seen here.

## Paths
- Results: `results/2026-12-27-ling33-tp4-campaign28.json` (repo root of spark-bench)
- Logs: `spark3:~/ling33/campaign28/run/<arm>/`
- Source read: `spark3:/var/tmp/models/ling33-runtime/pinned/vllm`, overlays `spark3:~/ling33/campaign28/kit`
  (same hashes as `~/ling33/kit`)
- `compare_arms.py`: run from a folder holding the five `<arm>/bench.json` copies.
