# Ling 3.3 Flash research, 2026-12-26 PT

The Mac mini campaign.sh process owns restoration. Its original launch path overnight.sh is now a reentry guard. Read night.log before making changes. Do not start a parallel runner.

## Matched 262K comparison

The control and dg262 logs on Spark3 in ~/ling33/arms show 28.10 vs 26.46 single-stream tok/s, 158.3 vs 152.1 at 16, and 1650.9 vs 2020.3 cold prompt tok/s at 18.8K. At 137K the first token arrived in 175.88 vs 71.37 seconds. Both passed all three recalls, math, tool call and the edit prefix test. These are individual runs. The DeepGEMM result also had a longer worst interleaved gap (1.857 vs 1.651 seconds).

## Three independent reviews

1. The [Dec 24 weights](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/5f452e1905d30e78829b2fb0b3bdd9ad461c80db) predate the suspect replacement. [Discussion](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/discussions/1) and [TensorFold](https://github.com/ashhart/TensorFold/pull/11922) support testing those weights with the later config. TensorFold's 3.39 tokens/round came from different hardware. fetch-original.sh checks the pin, tensor keys and zero pages. orig5 mirrors fp8t5 at 32K with eight sequences. Only advance to the 262K 16-sequence Humming test if the smoke gates pass and the step yield exceeds 1.5. Compare the first pair directly, treat orig5dg as exploratory.
2. The [CSA gate](https://github.com/vllm-project/vllm/blob/14ba2347a/vllm/models/bailing_v3/nvidia/ops/csa.py#L387-L400) and local dev872 config match (32,128,4,2048), 65536 compressed blocks. Disabling DeepGEMM globally changed attention as well as linear kernels. csa262 keeps the B12x linear selection and restores global support. Verify the actual linear counts and dispatch.log. A marker proves at least one call, including possible warmup. [DirectMesh](https://github.com/christopherowen/dgx-spark-networking/blob/6838c9b796f3ad38044fdf71eb7baf6b8021b04f/sparknet/integration/vllm/roce_all_reduce.py#L214-L244) is a future separate image comparison. Measure eager large collectives with it off and on in the same version.
3. Match dg262 UE8M0 quantization in the hybrid branch. The pinned fp8_utils.py deepgemm_post_process_fp8_weight_block requantizes F32-scaled weights in place. Clone weights and scales to preserve the small-batch path, with an estimated 3.7 GB/rank cost. Verify memory, dispatch, outputs and long-context recall before interpreting speed. The threshold may have little effect when prompts mostly fill 3328-token chunks.

## Reproduction

Generate hybrid1225.py and csa1225.py in the isolated Spark3 kit by piping pinned vllm/model_executor/kernels/linear/fp8/b12x.py and vllm/models/bailing_v3/nvidia/ops/csa.py through hybrid.py and mark_csa.py respectively. Both verify input hashes. The existing run_arms.sh syncs the kit via fabric. Install grade.py as ~/ling33/grade1225.py. Keep the original draft and standalone config. The experimental read-only bind overrides only the weight file.
