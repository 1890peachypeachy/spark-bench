# Ling 3.3 Flash on four GB10 nodes

Experimental preflight only. No throughput or quality claim. Use the [NVFP4 card](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4/tree/28a45d8cb4b27e403b5f2753b2f5641ac4191857) and [BF16 DSpark](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/209b980dcb8f20f130dabf04f279fdb4ecfe6f0c).
The ARM64 vLLM dev872 wheel at commit 999a4e760afe903c0e887dbf1969166fb621f077 supplied the CSA and draft support. Extract the wheel into pinned, run effort.py on that directory and draft.py on the draft directory with a separate output config path. Mount the generated config over the draft config read-only. Run test.py with PYTHONPATH=/pin and the same model mounts as the launcher. Check DRAFT_OK. The original bundled config resolved as MTP. The 3-layer draft does not inherit the target's 72-entry activation limits. Layer outputs use one-based positions in the runtime.

The experimental 1024/2048/4096 reasoning budgets follow the Ling 3.2 tuned launcher. Validate on live requests before relying on them.

## Isolated baseline

Use spark-lane check ling33-tp4 and spark-lane up ling33-tp4 on the controller after the previous workload has stopped. The launcher binds the API only on Spark 3 loopback port 8899, leaves client settings alone and requires all four GPUs. It uses 32K context, eight sequences, no draft, and the model card's custom processor flag with offline, verified weights. Monitor startup and verify via spark-lane verify ling33-tp4 before measuring. Stop using spark-lane down ling33-tp4. This archives logs and retains stopped containers.

Run python3 -u lingbench.py on Spark 3 alongside c1.py. The first valid run per group warms the cache. Report the median of three more. Single-request decode excludes first-token time. Four and eight simultaneous requests use the same code prompt and measure aggregate generated tokens per wall second including prompt processing. This is a warm synthetic screen. Counters reject windows containing extra requests.
