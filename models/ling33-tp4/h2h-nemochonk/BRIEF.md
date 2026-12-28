# Head to head: Ling 3.3 Flash vs NemoChonk-Flash-422B

Own this through execution. No subagents, no worker substitution.

## Goal
Decide which model better serves Victor's Alma agents: quality first, then speed. Give evidence, not a promotion.

## Read first
- ~/.config/alma/skills/{resolver,dgx-spark-benchmarking-ops,dgx-spark-lane-ground-truth,dgx-spark-lane-rotation,gb10-operations,dgx-spark-foreign-recipe-porting}/SKILL.md and files they point to
- models/ling33-tp4/hillclimb/campaign28/{README.md,bench28.py,runner28.py}
- ~/recipe-db/NemoChonk-Engine/{README.md,start-flash-tp4.sh,stop-flash-tp4.sh,scripts/tp4_config.sh,scripts/tp4_cluster.sh}

## Facts (re-check live state)
- Ling production: `ling33-tp4`, arm `d26k5_il5_opt1`, on all four Sparks. Rank order spark3,1,2,4. API 127.0.0.1:8899 on spark3; alias `ling33-alias.service` on spark3 port 8888. Rollback = start the ORIGINAL containers, ranks 1,2,3 then 0. `control.sh up` launches the older d26k5_il5, so do not use it to restore.
- NemoChonk head: spark1. Repo ~/NemoChonk-Engine, built, images `nemochonk-tp4-runtime:local` and `nemochonk-nfsd:local`, scripts/local.sh set, PORT 8890. Prep evidence in ~/nemochonk-prep/. Lossless weights are downloaded and verified in ~/models/hf/NemoChonk-Flash-422B-A24B-Preview. Do not download it again.
- FITQ-2 3.5 bpw is still downloading on spark1. Pane w6:pE's detached job owns it. Do not disturb it.

## Order, one model at a time, never co-loaded
1. Write and test the harness offline while production still serves.
2. Drain to idle, stop the alias, run Ling on its already loaded opt1 containers.
3. Stop Ling (keep containers), confirm memory, swap, GPU processes and ports are clear on all four, launch NemoChonk lossless and run the same suite.
4. Only if FITQ-2 is marked VERIFIED in ~/nemochonk-prep/download.status by then, run it as a third arm. Otherwise report it as pending; do not wait for it. Downloads and checksums must not run during timed sections; if one is active, wait for a quiet period or mark those numbers contaminated.
5. Stop NemoChonk and its NFS sidecar, restore Ling opt1, start the alias, pass an alias smoke test.

## Suite, identical prompts for each model
- Speed: one stream by category (code, JSON, math, prose), cold and warm prefill at about 18K and 137K, 4/8/16 streams, TTFT, worst decode gap during a long prefill. Tokenizers differ, so report server token counts AND wall-clock time per task. bench28.py reads vLLM metrics and logs; use client-side timing for both, and prove cold prefills are cold.
- Quality: the 16-task check plus at least 40 more tasks with programmatic grading, run in a sandbox where code executes. Repeat sampled tasks at least 3 times. Report pass counts with uncertainty.
- Agents: at least 20 synthetic multi-step tasks modelled on real Alma work: tool selection and arguments, parallel calls, recovery from a tool error, long instruction following, file edits, research summary from supplied text, business email in a given voice, long-context recall at 32K/137K/200K, refusing to invent missing facts. Send tools in OpenAI format through each server's real API. Grade by rule where possible; for writing, blind the model names and shuffle before judging.
- Use each model's recommended sampling and a comparable reasoning setting. State both. Record reasoning tokens separately.
- Vision: one small check on NemoChonk only; Ling's lane is untested for it.

## Limits
- Victor approved taking production offline for this test. Keep the outage as short as practical.
- Bind NemoChonk's HTTP server to 127.0.0.1 (HOST=127.0.0.1); its default is 0.0.0.0. NFS export and transfers stay on the RoCE fabric only. No other new exposure.
- Run detached on spark3 or spark1 with logs, an exclusive lock, and automatic Ling restore on any failure, crash or timeout. Prove the restore path with a dry run before stopping production.
- Follow gb10-operations for memory. Never use --restart unless-stopped. Do not touch jetsons, routing or unrelated services. Archive, never delete.
- Synthetic prompts only. No private traces, no secrets. No external sends, no push. Do not touch the public Ling recipe repo.
- After two failed launches of the same NemoChonk configuration, restore Ling and report the error.
- Each script that checks or measures should finish in about a minute unless a reliable result needs longer. Run independent checks in parallel.

## Done means
- Ling opt1 restored on all four Sparks, alias smoke test passing.
- One results JSON in results/, code and a short README in models/ling33-tp4/h2h-nemochonk/, committed locally with the no-reply address 1890peachypeachy@users.noreply.github.com.
- Report: side-by-side table, quality and agent results with failures quoted, contaminated or skipped sections, log paths, commit, and a recommendation with its confidence.
