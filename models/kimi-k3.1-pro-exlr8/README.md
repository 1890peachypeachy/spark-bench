# Kimi-K3.1-Pro EXLR8 k1p5 — landed weights (download-only, 2026-12-05)

**Status: downloaded and sha256-verified on spark1. NOT wired to any lane — no recipe, no serving.**

- **Pack:** `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` @ `84b2e312cd722750104c1730ec89d468ef56760b` (EXLR8 v4, manifest `k1p5`; 2.8T total / 104B active MoE, 1M ctx)
- **Landed at:** `spark1:~/models/Kimi-K3.1-Pro-exlr8-k1p5` — 757 files, 564 GiB on disk (605 GB), spark1 root now 67% used (1.2 T free)
- **Layout:** `experts/` 276 safetensors (92 × k1p5 5.55 GB + 92 × k2 + 92 × index), `dense/` 94 BF16 safetensors (89.8 GB), `hashes/` 370 sidecars, `manifests/`, tokenizer/code files
- **Verification (2026-12-05):** repo `SHA256SUMS` — **753/753 OK, 0 failures** (all 370 safetensors + 383 small payload files); remaining 4 files (README/LICENSE/.gitattributes/SHA256SUMS) size-checked via Hub manifest. `VERIFIED.txt` on `spark1:~/kimi-dl-k31/`.
- **Fit:** card says 6× Spark (768 GB) fully resident; **4× Spark (512 GB) needs light NVMe expert offload** — 564 GiB > 512 GB UMA. Serving path would be a gr8 recipe adapted from [`glm-5.3-exlr8-4x-spark`](../../glm-5.3-exlr8-4x-spark) (same engine, same kindlingai release format); that adaptation is a separate, unstarted task.

## How it was downloaded (reusable method)

4-lane parallel split per the fleet bulk-transfer method (`infrastructure/fleet-bulk-transfers`):

- Byte-balanced split: spark1 164 GB (all small files, direct into final dir), spark2 164 GB, spark3 164 GB, spark4 113 GB (capped for its 235 GB free disk). Lists built from the `?blobs=true` tree API, greedy by filled fraction.
- Per-node `hf_hub_download` runner (6 threads, 6 tries/file, revision-pinned) in tmux, `~/kimi-dl-k31/` on each node.
- Fan-in: **pull-watcher on spark1** (rsync `-aL` over fabric `10.73.0.x`) — note spark4→spark1 ssh has no key, spark1→helpers works, so spark1 pulls.
- Verifier on spark1 gated on all four `.HALF_DONE` markers + `ALL_FANIN_DONE`.
- Wall time: ~3 h 04 m total (10:44 → 13:47 PT) for 605 GB + fan-in + verify, ~68 MB/s aggregate steady (2.6 h of it was the WAN pull).

### Gotchas hit (2026-12-05)

- **Xet transport wedge, same class as before:** with `hf_xet` installed, big shards sat at zero-byte `.incomplete` — aggregate 2–12 MB/s while plain-HTTPS range probes read 50–60 MB/s per node. Fix: `HF_HUB_DISABLE_XET=1` (now baked into `download/runner.py`). Rate went 12 → 68 MB/s aggregate immediately.
- **Manifest `lfs.oid` key mismatch:** the models `?blobs=true` API's LFS hash is not under `oid` in this response shape, so a manifest-verifier built on `oid` silently degrades to size-only checks. The repo's own `SHA256SUMS` is the stronger gate anyway — use it when the pack ships one.
- Helpers kept their staging slices after fan-in (they are byte-duplicates, reclaimable per the fleet reclaim gate): spark2 `~/kimi-dl-k31/files` 155 G, spark3 154 G (node now 86% used), spark4 106 G (86% used). Clearing them is gated on the operator, not done.

## Files

- `download/runner.py` — per-node slice downloader (Xet disabled, pinned rev)
- `download/fanin_pull.sh` — spark1-side pull watcher
- `download/verify_kimi.py` — marker-gated final verifier
- Split lists are regenerable from the Hub tree API; see README history above for node shares.
