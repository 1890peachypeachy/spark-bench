import sys,hashlib
s=sys.stdin.read()
assert hashlib.sha256(s.encode()).hexdigest()=='f88e2322ac8c622f99d6a554b33a2665262515272a26d0ab33507a23c3d6b8fe'
mark='        layer.b12x_warmup_provider = self'
assert s.count(mark)==2
print(s.replace(mark,mark+'''
        import os
        from .deep_gemm import DeepGemmFp8BlockLinearKernel as DG
        from vllm.model_executor.layers.quantization.utils.fp8_utils import deepgemm_post_process_fp8_weight_block
        self.cutoff = int(os.environ["LING_CUTOFF"])
        layer.ling_dg = None
        if not getattr(layer, "is_bmm", False) and DG.can_implement(self.config)[0]:
            dg = DG(self.config)
            assert dg.is_deep_gemm_supported and dg.use_deep_gemm_e8m0
            p = self._get_layer_params(layer)
            w, scale = deepgemm_post_process_fp8_weight_block(p.weight.clone(), p.block_scale.clone(), tuple(layer.weight_block_size), True)
            assert w.data_ptr() != p.weight.data_ptr()
            layer.ling_weight = w
            layer.ling_scale = scale
            layer.ling_dg = dg

    def apply_weights(self, layer, x, bias=None, **kwargs):
        if layer.ling_dg is not None and isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16 and x.numel() // x.shape[-1] >= self.cutoff:
            a, scales = layer.ling_dg.quant_fp8(x.reshape(-1, x.shape[-1]))
            out = layer.ling_dg.apply_block_scaled_mm(a, layer.ling_weight, scales, layer.ling_scale)
            if bias is not None:
                out = out + bias
            if not getattr(self, "_logged_ling", False):
                print("LING_HYBRID_DG", self.cutoff, a.shape, flush=True)
                self._logged_ling = True
            return out.view(*x.shape[:-1], out.shape[-1])
        return super().apply_weights(layer, x, bias, **kwargs)
''',1))
