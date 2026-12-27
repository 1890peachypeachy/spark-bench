"""CPU smoke test for the TP4 calibration overlay with synthetic activations."""
import os
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import calibrate_w4a4_scales as probe


def test_roundtrip():
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LING33_CALIB_DIR=root):
        ns = {}
        exec(probe._MODELOPT_CALIB_HELPER, ns)
        ns["_l33_install_humming_calib_hook"] = lambda *a, **k: None
        layer = NS(layer_name="model.layers.4.mlp.experts", local_num_experts=512,
                   w13_weight=torch.ones(1), w13_input_scale=torch.zeros(512, 2),
                   w2_input_scale=torch.zeros(512))
        method = NS(moe_kernel=NS(fused_experts=NS()), use_a16=False)
        for rank in range(4):
            method.moe = NS(tp_rank=rank, activation="MoEActivation.SILU")
            ns["_l33_maybe_attach_calib"](method, layer)
            state = ns["_L33_CALIB_STATE"][4]
            state["calls"] = 8
            state["w13_amax"].fill_(rank+1)
            state["w2_amax"].fill_(5-rank)
            state["w2_hits"].fill_(10)
            ns["_l33_flush_layer"](4, root, rank)
        args = NS(nodes="local,local,local,local", remote_dir=root, staging_dir=root+"/merged",
                  layers="4", margin=1., min_hits=8, out=root+"/scales.pt")
        probe.cmd_merge(args)
        os.environ["LING33_CALIB_SCALES_PATH"] = args.out
        ns["_l33_maybe_inject_scales"](method, layer)
        torch.testing.assert_close(layer.w13_input_scale*2688, torch.full((512,2),4.))
        torch.testing.assert_close(layer.w2_input_scale*2688, torch.full((512,),5.))


if __name__ == "__main__":
    test_roundtrip()
