# Investigate one wrong repeat lookup (Ling 3.3 TP4, campaign28)

No subagents. Find the cause if the evidence supports one; otherwise rank causes and say what would separate them.

## Evidence
- Arm c28_b7168 only, 2026-12-27 11:11:16-11:11:35. Six sequential temperature-0 requests over one 27,231-token document. The sixth, the repeat of "locker 7", answered `Kestrel`; correct is `Mallow`, which the fifth, identical request had answered. `Kestrel` is the correct answer for locker 3 in the SAME document, asked in requests 1-2.
- Requests 2-6 each reported 26,880 prefix hit tokens (15 blocks of 1792), leaving 351 to recompute. No preemptions.
- The other four arms (batch 5376) got 6/6 each. That is 1 miss in 6 requests at 7168 against 0 in 24, so the batch size is not established as the cause.
- Data: results/2026-12-27-ling33-tp4-campaign28.json; harness `ledger()` and `ask()` in models/ling33-tp4/hillclimb/campaign28/bench28.py; spark3:~/ling33/campaign28/run/c28_b7168/ (engine-rank0..3.log, bench.json). Live engine source: spark3:/var/tmp/models/ling33-runtime/pinned/vllm plus overlays in spark3:~/ling33/kit (fp8.py, csa1225.py, scheduler_il.py, speculator.py).

## Hypotheses to test, not assume
1. Restored linear-attention (KDA) or CSA state is wrong at a cache hit. Note: five 5376 chunks end exactly at 26,880, the cached prefix; 7168 chunks end at 21,504 and 28,672, so 26,880 falls mid-chunk. Check how and where state is saved for prefix caching, and whether chunk ends get clipped to save points.
2. Stale state or slot reuse from an earlier request, in the target or the DSpark draft, including bookkeeping after rejected draft tokens.
3. DSpark acceptance lets a wrong token through at temperature 0.
4. Ordinary numeric nondeterminism (MoE kernels, reduction order, a different step or batch shape) flipping a near-tie. A competing name from another locker is a plausible runner-up, so check rather than dismiss.
5. Harness fault: text collection, reasoning text, the 24-token cap, metrics timing, request mix-up.
Also search upstream vLLM issues and changes for hybrid-cache or DSpark correctness bugs after dev872 (999a4e760).

## Limits
- Worker w6:pG is running a head to head on these GPUs. Until it reports Ling restored and the alias is active, do ONLY offline work: code reading, logs, CPU-only tests, upstream search. No requests to any model server, no GPU use, no container changes, no heavy disk or CPU load on any Spark. Copy logs to the Mac to analyse them.
- After that, you may send a short idle-time test to live opt1 on spark3 127.0.0.1:8899: same document generator, many repeats, logprobs for the answer token, cache hit against a fresh salt. Check first that no one else is using the lane, stop if real requests arrive, keep it to a few minutes. If the lane is still busy when offline work is done, stop and report with that test script ready.
- Reproducing at batch 7168 needs another production outage. Do NOT do it. Write the smallest A/B plan with the sample size needed.
- Do not change production or the public repo. Synthetic prompts only. No external sends. Archive, never delete.
- Measuring scripts should finish in about a minute unless a reliable result needs longer.

## Return
Answer first: could this affect production opt1, and how sure are you? Then cause or ranked causes with file:line evidence, what was ruled out, exact test counts, the A/B plan, and paths. Save notes in models/ling33-tp4/ledger-miss/README.md and commit only that folder locally as 1890peachypeachy@users.noreply.github.com.
