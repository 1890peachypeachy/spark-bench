# Ling-3.2-flash archive (2026-12-11, Victor: "Archive all ling things. I'm not happy with the model.")
The NAS (huang-nas) was offline, so the weights are archived by reference. Both repos are public on HF at pinned revisions:
- Tech2wild/Ling-3.2-flash-NVFP4 @ cbea2ab5feb82efd3488f2e0b3045929c5ad2ab8 (331 GB, the lane ling32-tp4 served it)
- kindlingai/ling-3.2-flash-exlr8-k2-k3-k4 @ 63958b34cca484079aef9367ba9a90786782d5fd (606 GB, never served)
Recipes: github 1890peachypeachy/Ling-3.2-flash-NVFP4-4x-DGX-Spark-Tuned (v13) + tonyd2wild upstream.
In this folder: home-*.tgz = run dirs, launchers and download manifests from each node; recipe-clone-spark3-with-uncommitted.tgz =
the node clone WITH uncommitted launch-hermes-v11/v12, exp/ and patches/patched/protocol.py (the reasoning_effort map patch);
var-tmp-ling32-spark2.tgz = spark2 staging tree without weights. Image ling32-vllm:v12-sparknet was removed (rebuildable from the recipe).
