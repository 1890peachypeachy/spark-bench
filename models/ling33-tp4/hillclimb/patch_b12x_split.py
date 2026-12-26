"""b12x for the SiLU expert layers, Marlin for the clamped (swiglustep) ones. Usage: patch_b12x_split.py IN OUT (oracle/nvfp4.py)."""
import sys
s = open(sys.argv[1]).read()
a = "    oracle = NvFp4MoEKernelOracle(config, weight_key, activation_key)\n"
assert s.count(a) == 1
s = s.replace(a, '''    if requested_backend == NvFp4MoeBackend.B12X and not B12X_ACT(config.activation):
        requested_backend = NvFp4MoeBackend.MARLIN
''' + a)
b = "def select_nvfp4_moe_backend("
s = s.replace(b, '''def B12X_ACT(activation) -> bool:
    from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

    return B12xExperts._supports_activation(activation)


''' + b, 1)
compile(s, "nvfp4", "exec"); open(sys.argv[2], "w").write(s); print("PATCH_OK")
