#!/usr/bin/env python3
"""Prepare overlays, drive activation calibration, and merge TP4 scales for
Ling-3.3-flash NVFP4 W4A4 on B12x (60 SiLU MoE layers) + Humming W4A16
(8 SWIGLUSTEP layers, 64-71).

Why this avoids a 272 GB checkpoint copy:
  - /var/tmp/models/Ling-3.3-flash-NVFP4/experts-*.safetensors already holds
    all 104,448 F32 `input_scale` placeholders, all equal to 1.0 (verified on
    layers 4, 15, 32, 63, 64, 71).
  - Instead of rewriting 60 x 4.53 GB shards, we calibrate ~418 KB of static
    input scales into `input_scales.pt` and inject them in
    `ModelOptNvFp4FusedMoE.process_weights_after_loading`.

Scale convention (verified in vLLM pinned dev872 + b12x):
  - ModelOpt stores input_scale = amax / (6.0 * 448.0) = amax / 2688.0
    (modelopt.py:2769, _impl.py:6643-6665).
  - oracle/nvfp4.py:600 and fused_moe/b12x.py:580 invert it:
    a1_gscale = 1.0 / w13_input_scale, a2_gscale = 1.0 / w2_input_scale.
  - w13_input_scale is saved UNIFORM per layer (max across all tokens/experts)
    so B12xExperts's `can_share_input()` returns True and quantizes each
    token's FC1 input once instead of 8x (_impl.py:599-619).
  - w2_input_scale is saved per expert [E] (TP4-reduced MAX across ranks) with
    fallback to layer max for experts with < --min-hits tokens; set
    LING33_W4A4_UNIFORM_A2=1 at serve time to A/B uniform a2_gscale.

Modes:
  patch  -- Read pinned vLLM files on Spark3 and emit patched copies into
            --out-dir (never modifies /pin).
  drive  -- Send a diverse calibration corpus (~64K-256K prompt tokens) to a
            live calibration server on --url (default http://127.0.0.1:8899).
  merge  -- Collect rank{0..3}.layer*.pt across Spark nodes via RoCE
            (10.73.0.x) and emit merged input_scales.pt.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

NVFP4_SCALE_DIV = 6.0 * 448.0  # FP4 E2M1 max (6) * FP8 E4M3 max (448) = 2688.0

# ModelOpt hook injected right after `w13_weight_scale_2 = ...` in
# ModelOptNvFp4FusedMoE.process_weights_after_loading (modelopt.py:1172).
_MODELOPT_CALIB_HELPER = r'''
# --- ling33 w4a4 static-scale calibration / injection helper ---
import os as _l33_os
import re as _l33_re
import torch as _l33_torch

_L33_CALIB_STATE: dict[int, dict] = {}
_L33_HOOK_INSTALLED = False


def _l33_layer_idx(prefix: str) -> int | None:
    m = _l33_re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    return int(m.group(1)) if m else None


def _l33_flush_layer(layer_idx: int, calib_dir: str, tp_rank: int) -> None:
    st = _L33_CALIB_STATE.get(layer_idx)
    if st is None:
        return
    _l33_os.makedirs(calib_dir, exist_ok=True)
    tmp = _l33_os.path.join(calib_dir, f"rank{tp_rank}.layer{layer_idx:02d}.pt.tmp")
    dst = _l33_os.path.join(calib_dir, f"rank{tp_rank}.layer{layer_idx:02d}.pt")
    payload = {
        "layer_idx": layer_idx,
        "tp_rank": tp_rank,
        "calls": int(st["calls"]),
        "w13_amax": float(st["w13_amax"].item()),
        "w2_amax": st["w2_amax"].detach().cpu(),
        "w2_hits": st["w2_hits"].detach().cpu(),
    }
    _l33_torch.save(payload, tmp)
    _l33_os.replace(tmp, dst)


def _l33_install_humming_calib_hook(calib_dir: str, flush_every: int = 8) -> None:
    global _L33_HOOK_INSTALLED
    if _L33_HOOK_INSTALLED:
        return
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as _fhm

    _orig_grp_apply = _fhm.HummingGroupedExperts.apply
    _orig_idx_apply = _fhm.HummingIndexedExperts.apply

    def _record_w13(layer_idx: int, hidden_states: _l33_torch.Tensor, tp_rank: int) -> None:
        st = _L33_CALIB_STATE.get(layer_idx)
        if st is None:
            return
        amax = hidden_states.detach().abs().max().to(_l33_torch.float32)
        _l33_torch.maximum(st["w13_amax"], amax, out=st["w13_amax"])

    def _record_w2_from_gate_up(
        layer_idx: int,
        gate_up: _l33_torch.Tensor,
        expert_offsets: _l33_torch.Tensor | None,
        topk_ids: _l33_torch.Tensor | None,
        inter_dim: int,
    ) -> None:
        st = _L33_CALIB_STATE.get(layer_idx)
        if st is None:
            return
        # Gate/up order in vLLM gate_up_output is [:, :inter_dim] = gate, [:, inter_dim:] = up.
        # Compute in chunks of 4096 rows to keep peak temporary memory tiny on unified memory.
        if expert_offsets is not None:
            n_valid = int(expert_offsets[-1].item())
            if n_valid <= 0:
                return
            gu = gate_up[:n_valid]
            act_absmax = _l33_torch.empty((n_valid,), dtype=_l33_torch.float32, device=gu.device)
            for s in range(0, n_valid, 4096):
                e_ = min(s + 4096, n_valid)
                g = gu[s:e_, :inter_dim].float()
                u = gu[s:e_, inter_dim : 2 * inter_dim].float()
                act_absmax[s:e_] = (_l33_torch.nn.functional.silu(g) * u).abs().amax(dim=1)
            counts = expert_offsets.diff().long()
            ids = _l33_torch.repeat_interleave(
                _l33_torch.arange(counts.numel(), device=gu.device), counts, output_size=n_valid)
            st["w2_amax"].scatter_reduce_(0, ids, act_absmax, reduce="amax", include_self=True)
            st["w2_hits"].add_(counts)
        elif topk_ids is not None:
            flat_ids = topk_ids.reshape(-1)
            valid = flat_ids >= 0
            if not bool(valid.any().item()):
                return
            gu = gate_up[valid]
            ids = flat_ids[valid]
            n_valid = int(gu.shape[0])
            act_absmax = _l33_torch.empty((n_valid,), dtype=_l33_torch.float32, device=gu.device)
            for s in range(0, n_valid, 4096):
                e_ = min(s + 4096, n_valid)
                g = gu[s:e_, :inter_dim].float()
                u = gu[s:e_, inter_dim : 2 * inter_dim].float()
                act_absmax[s:e_] = (_l33_torch.nn.functional.silu(g) * u).abs().amax(dim=1)
            st["w2_amax"].scatter_reduce_(0, ids.long(), act_absmax, reduce="amax", include_self=True)
            ones = _l33_torch.ones_like(ids, dtype=_l33_torch.int64)
            st["w2_hits"].scatter_add_(0, ids.long(), ones)

    def _wrapped_grp_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                           activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                           workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        layer_idx = getattr(self, "_l33_layer_idx", None)
        st = _L33_CALIB_STATE.get(layer_idx) if layer_idx is not None else None
        if st is not None and not _l33_torch.cuda.is_current_stream_capturing():
            _record_w13(layer_idx, hidden_states, st["tp_rank"])
            orig_proc = self.process_input
            def _tap_proc(proj, *args, **kwargs):
                if proj == "w2" and "inputs" in kwargs:
                    _record_w2_from_gate_up(
                        layer_idx,
                        kwargs["inputs"],
                        getattr(self, "_l33_last_offsets", None),
                        None,
                        self._intermediate_dim,
                    )
                return orig_proc(proj, *args, **kwargs)
            orig_hf = self.humming_forward
            def _tap_hf(proj, *args, **kwargs):
                if proj == "w13" and "expert_layout" in kwargs:
                    self._l33_last_offsets = kwargs["expert_layout"]
                return orig_hf(proj, *args, **kwargs)
            self.process_input = _tap_proc
            self.humming_forward = _tap_hf
            try:
                res = _orig_grp_apply(
                    self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                    activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                    workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
                )
            finally:
                self.process_input = orig_proc
                self.humming_forward = orig_hf
            st["calls"] += 1
            if st["calls"] == 1 or st["calls"] % flush_every == 0:
                _l33_flush_layer(layer_idx, calib_dir, st["tp_rank"])
            return res
        return _orig_grp_apply(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids,
            activation, global_num_experts, expert_map, a1q_scale, a2_scale,
            workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
        )

    def _wrapped_idx_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                           activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                           workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        layer_idx = getattr(self, "_l33_layer_idx", None)
        st = _L33_CALIB_STATE.get(layer_idx) if layer_idx is not None else None
        if st is not None and not _l33_torch.cuda.is_current_stream_capturing():
            _record_w13(layer_idx, hidden_states, st["tp_rank"])
            orig_proc = self.process_input
            def _tap_proc(proj, *args, **kwargs):
                if proj == "w2" and "inputs" in kwargs:
                    _record_w2_from_gate_up(
                        layer_idx, kwargs["inputs"], None, topk_ids, self._intermediate_dim
                    )
                return orig_proc(proj, *args, **kwargs)
            self.process_input = _tap_proc
            try:
                res = _orig_idx_apply(
                    self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                    activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                    workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
                )
            finally:
                self.process_input = orig_proc
            st["calls"] += 1
            if st["calls"] == 1 or st["calls"] % flush_every == 0:
                _l33_flush_layer(layer_idx, calib_dir, st["tp_rank"])
            return res
        return _orig_idx_apply(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids,
            activation, global_num_experts, expert_map, a1q_scale, a2_scale,
            workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
        )

    _fhm.HummingGroupedExperts.apply = _wrapped_grp_apply
    _fhm.HummingIndexedExperts.apply = _wrapped_idx_apply
    _L33_HOOK_INSTALLED = True


def _l33_maybe_attach_calib(self, layer) -> None:
    calib_dir = _l33_os.environ.get("LING33_CALIB_DIR", "").strip()
    if not calib_dir:
        return
    if str(getattr(self.moe, "activation", "")) != "MoEActivation.SILU":
        return
    prefix = layer.layer_name
    layer_idx = _l33_layer_idx(prefix)
    if layer_idx is None:
        raise ValueError(prefix)
    flush_every = int(_l33_os.environ.get("LING33_CALIB_FLUSH_EVERY", "8"))
    _l33_install_humming_calib_hook(calib_dir, flush_every=flush_every)
    tp_rank = int(self.moe.tp_rank)
    num_e = int(layer.local_num_experts)
    dev = layer.w13_weight.device
    _L33_CALIB_STATE[layer_idx] = {
        "tp_rank": tp_rank,
        "calls": 0,
        "w13_amax": _l33_torch.zeros((), dtype=_l33_torch.float32, device=dev),
        "w2_amax": _l33_torch.zeros((num_e,), dtype=_l33_torch.float32, device=dev),
        "w2_hits": _l33_torch.zeros((num_e,), dtype=_l33_torch.int64, device=dev),
    }
    if self.moe_kernel is not None:
        self.moe_kernel.fused_experts._l33_layer_idx = layer_idx


def _l33_maybe_inject_scales(self, layer) -> None:
    path = _l33_os.environ.get("LING33_CALIB_SCALES_PATH", "").strip()
    if not path or self.use_a16:
        return
    prefix = layer.layer_name
    layer_idx = _l33_layer_idx(prefix)
    if layer_idx is None:
        raise RuntimeError(f"Cannot parse layer index from prefix={prefix!r}")
    data = _l33_torch.load(path, map_location=layer.w13_input_scale.device, weights_only=True)
    if layer_idx not in data:
        raise KeyError(f"Layer {layer_idx} missing from calibrated scales {path}")
    entry = data[layer_idx]
    w13_s = entry["w13_input_scale"].to(dtype=_l33_torch.float32, device=layer.w13_input_scale.device)
    if _l33_os.environ.get("LING33_W4A4_UNIFORM_A2", "0") == "1":
        w2_val = float(entry["w2_layer_max"]) / 2688.0
        w2_s = _l33_torch.full_like(layer.w2_input_scale.data, max(w2_val, 1e-8))
    else:
        w2_s = entry["w2_input_scale"].to(dtype=_l33_torch.float32, device=layer.w2_input_scale.device)
    if w13_s.shape != layer.w13_input_scale.shape:
        w13_s = w13_s.reshape(layer.w13_input_scale.shape)
    if w2_s.shape != layer.w2_input_scale.shape:
        w2_s = w2_s.reshape(layer.w2_input_scale.shape)
    layer.w13_input_scale.data.copy_(w13_s)
    layer.w2_input_scale.data.copy_(w2_s)
# --- end ling33 w4a4 helper ---
'''


def cmd_patch(args: argparse.Namespace) -> None:
    pinned = Path(args.pinned_vllm)
    kit = Path(args.kit_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. fp8_w4a4.py (derived from kit/fp8.py so hybrid FP8T trunk logic stays exact)
    fp8_src = (kit / "fp8.py").read_text()
    old_fp8 = (
        '                return ModelOptNvFp4FusedMoE(\n'
        '                    quant_config=ModelOptNvFp4Config("W4A16_NVFP4", True, None, [], 16),\n'
        '                    moe_config=layer.moe_config,\n'
        '                )'
    )
    new_fp8 = (
        '                from vllm.model_executor.layers.fused_moe.activation import MoEActivation\n'
        '                _l33_w4a4 = (\n'
        '                    _l33_os_getenv("LING33_W4A4_SILU", "0") == "1"\n'
        '                    and layer.moe_config.activation == MoEActivation.SILU\n'
        '                )\n'
        '                _l33_algo = "NVFP4" if _l33_w4a4 else "W4A16_NVFP4"\n'
        '                return ModelOptNvFp4FusedMoE(\n'
        '                    quant_config=ModelOptNvFp4Config(_l33_algo, True, None, [], 16),\n'
        '                    moe_config=layer.moe_config,\n'
        '                )'
    )
    if old_fp8 not in fp8_src:
        raise RuntimeError("Anchor not found in kit/fp8.py")
    fp8_dst = fp8_src.replace(
        "import os\n", "import os\nfrom os import getenv as _l33_os_getenv\n", 1
    ).replace(old_fp8, new_fp8, 1)
    if "from os import getenv as _l33_os_getenv" not in fp8_dst:
        fp8_dst = "from os import getenv as _l33_os_getenv\n" + fp8_dst
    (out / "fp8_w4a4.py").write_text(fp8_dst)

    # 2. oracle_nvfp4_w4a4.py (derived from kit/oracle_nvfp4.py; route non-B12X_ACT
    #    layers 64-71 to HUMMING instead of slower MARLIN)
    ora_src = (kit / "oracle_nvfp4.py").read_text()
    old_ora = (
        "    if requested_backend == NvFp4MoeBackend.B12X and not B12X_ACT(config.activation):\n"
        "        requested_backend = NvFp4MoeBackend.MARLIN"
    )
    new_ora = (
        "    if requested_backend == NvFp4MoeBackend.B12X and not B12X_ACT(config.activation):\n"
        "        requested_backend = NvFp4MoeBackend.HUMMING"
    )
    if old_ora not in ora_src:
        raise RuntimeError("Anchor not found in kit/oracle_nvfp4.py")
    (out / "oracle_nvfp4_w4a4.py").write_text(ora_src.replace(old_ora, new_ora, 1))

    # 3. modelopt_w4a4.py (derived from pinned modelopt.py; adds calibration hook
    #    during Humming pass and calibrated scale injection during B12x W4A4 pass)
    mo_src = (pinned / "model_executor/layers/quantization/modelopt.py").read_text()
    anchor_inject = "        w13_weight_scale_2 = layer.w13_weight_scale_2[:, 0].contiguous()\n"
    anchor_attach = "        self._build_moe_kernel(layer)\n"
    if mo_src.count(anchor_inject) != 1:
        raise RuntimeError(f"Expected 1 inject anchor in modelopt.py, got {mo_src.count(anchor_inject)}")
    if anchor_attach not in mo_src:
        raise RuntimeError("Attach anchor not found in modelopt.py")
    # Insert attach only in ModelOptNvFp4FusedMoE.process_weights_after_loading
    split_marker = "class ModelOptNvFp4FusedMoE(FusedMoEMethodBase):"
    head, tail = mo_src.split(split_marker, 1)
    tail = tail.replace(
        anchor_inject,
        "        _l33_maybe_inject_scales(self, layer)\n" + anchor_inject,
        1,
    )
    tail = tail.replace(
        "        self._build_moe_kernel(layer)\n\n    def _build_moe_kernel",
        "        self._build_moe_kernel(layer)\n        _l33_maybe_attach_calib(self, layer)\n\n    def _build_moe_kernel",
        1,
    )
    mo_dst = head + _MODELOPT_CALIB_HELPER + "\n" + split_marker + tail
    if "_l33_maybe_attach_calib(self, layer)" not in mo_dst:
        raise RuntimeError("Failed to insert _l33_maybe_attach_calib into modelopt.py")
    (out / "modelopt_w4a4.py").write_text(mo_dst)

    print(f"Wrote patched overlays to {out}: fp8_w4a4.py, oracle_nvfp4_w4a4.py, modelopt_w4a4.py")


def _build_corpus(n_prompts: int, seq_len: int) -> list[dict]:
    """Deterministic multi-domain corpus covering code, JSON/tools, math, prose."""
    blocks = {
        "code": (
            "def fused_moe_block(x, w13, w2, topk_ids, topk_weights):\n"
            "    # Group tokens by expert and apply SiLU(gate) * up before down_proj\n"
            "    out = []\n"
            "    for tok in range(len(x)):\n"
            "        acc = 0.0\n"
            "        for eid, wt in zip(topk_ids[tok], topk_weights[tok]):\n"
            "            acc += wt * (w2[eid] * (w13[eid] * x[tok]))\n"
            "        out.append(acc)\n"
            "    return out\n\n"
        ),
        "json": (
            '{"tool_call":{"name":"run_benchmark","arguments":{"arm":"w4a4_b12x",'
            '"max_model_len":262144,"max_num_batched_tokens":6656,"kv_cache_dtype":"fp8",'
            '"metrics":["ttft_ms","prefill_tps","c1_tps","accept_len"],"pass":true}}}\n'
        ),
        "math": (
            "Let A in R^{m x k} and W in R^{n x k}. In NVFP4 E2M1 with E4M3 group-16 "
            "block scales and a global FP32 factor s = amax / (6 * 448), the clipping "
            "bound satisfies |x_i| <= 2688 * s. Summing over k=4096 yields variance "
            "bound O(k * eps^2) with eps = 2^{-3}.\n"
        ),
        "prose": (
            "When evaluating a quantized mixture-of-experts model on unified-memory "
            "Blackwell hardware, calibration must span short tool calls, structured "
            "JSON schemas, mathematical reasoning, Python kernels, and long context "
            "prefixes so both common and specialized experts observe realistic activations.\n"
        ),
    }
    keys = list(blocks.keys())
    target_chars = seq_len * 4  # rough ~4 chars/token
    prompts = []
    for i in range(n_prompts):
        domain = keys[i % len(keys)]
        seed = blocks[domain]
        reps = max(1, target_chars // len(seed))
        text = f"[calib #{i} domain={domain}]\n" + (seed * reps)[:target_chars]
        prompts.append({"domain": domain, "text": text})
    return prompts


def cmd_drive(args: argparse.Namespace) -> None:
    prompts = _build_corpus(args.num_prompts, args.seq_chars // 4)
    url = args.url.rstrip("/") + "/v1/chat/completions"
    t0 = time.time()
    total_prompt_toks = 0
    for i, item in enumerate(prompts):
        body = json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": item["text"]}],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
        except urllib.error.URLError as exc:
            print(f"ERROR on prompt {i}: {exc}", file=sys.stderr)
            raise
        ptoks = data.get("usage", {}).get("prompt_tokens", 0)
        total_prompt_toks += ptoks
        if (i + 1) % 8 == 0 or i + 1 == len(prompts):
            dt = time.time() - t0
            print(
                f"[{i+1:3d}/{len(prompts)}] domain={item['domain']:5s} "
                f"prompt_toks={total_prompt_toks} elapsed={dt:.1f}s "
                f"({total_prompt_toks/max(dt,1e-6):.0f} tok/s)",
                flush=True,
            )
    print(f"Calibration drive complete: {len(prompts)} prompts, {total_prompt_toks} prompt tokens.")


def cmd_merge(args: argparse.Namespace) -> None:
    import torch

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    nodes = args.nodes.split(",")  # e.g. local,spark@10.73.0.1,spark2@10.73.0.2,spark4@10.73.0.4
    if len(nodes) != 4:
        raise ValueError("TP4 requires four ranks")
    for r, host in enumerate(nodes):
        dst = staging / f"rank{r}"
        dst.mkdir(parents=True, exist_ok=True)
        if host == "local":
            cmd = ["bash", "-c", f"cp -f {args.remote_dir}/rank{r}.layer*.pt {dst}/"]
        else:
            cmd = ["scp", "-q", f"{host}:{args.remote_dir}/rank{r}.layer*.pt", f"{dst}/"]
        subprocess.run(cmd, check=True)

    merged: dict[int, dict] = {}
    layers = [int(x) for x in args.layers.split(",")]
    for layer_idx in layers:
        w13_amax = 0.0
        w2_amax = None
        w2_hits = None
        for r in range(len(nodes)):
            fp = staging / f"rank{r}" / f"rank{r}.layer{layer_idx:02d}.pt"
            if not fp.exists():
                raise FileNotFoundError(f"Missing calibration dump: {fp}")
            d = torch.load(fp, map_location="cpu", weights_only=True)
            if (d["tp_rank"], d["layer_idx"]) != (r, layer_idx):
                raise ValueError(f"Wrong rank or layer in {fp}")
            if not (0 < d["w13_amax"] < float("inf") and torch.isfinite(d["w2_amax"]).all()
                    and d["w2_amax"].max() > 0 and d["w2_hits"].sum() > 0):
                raise ValueError(f"Invalid activation stats in {fp}")
            w13_amax = max(w13_amax, float(d["w13_amax"]))
            wa = d["w2_amax"].float()
            wh = d["w2_hits"].long()
            w2_amax = wa.clone() if w2_amax is None else torch.maximum(w2_amax, wa)
            w2_hits = wh.clone() if w2_hits is None else (w2_hits + wh)
        assert w2_amax is not None and w2_hits is not None
        num_e = int(w2_amax.numel())
        seen_mask = w2_hits >= args.min_hits
        if bool(seen_mask.any()):
            w2_layer_max = float(w2_amax[seen_mask].max().item())
        else:
            w2_layer_max = float(w2_amax.max().item())
        # Fill cold/rare experts with layer max to prevent overflow/zero-scale.
        w2_eff = torch.where(seen_mask, w2_amax, torch.full_like(w2_amax, w2_layer_max))
        w13_scale_val = max(w13_amax * args.margin / NVFP4_SCALE_DIV, 1e-8)
        w2_scale = torch.clamp(w2_eff * args.margin / NVFP4_SCALE_DIV, min=1e-8)
        merged[layer_idx] = {
            "w13_input_scale": torch.full((num_e, 2), w13_scale_val, dtype=torch.float32),
            "w2_input_scale": w2_scale.to(torch.float32),
            "w13_amax": w13_amax,
            "w2_layer_max": w2_layer_max,
            "w2_cold_experts": int((~seen_mask).sum().item()),
            "w2_hits_total": int(w2_hits.sum().item()),
        }
        print(
            f"layer {layer_idx:02d}: w13_amax={w13_amax:.4f} (s={w13_scale_val:.6g}) "
            f"w2_max={w2_layer_max:.4f} cold={merged[layer_idx]['w2_cold_experts']}/{num_e} "
            f"hits={merged[layer_idx]['w2_hits_total']}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out_path)
    print(f"Saved merged calibrated scales to {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("patch")
    p.add_argument("--pinned-vllm", default="/var/tmp/models/ling33-runtime/pinned/vllm")
    p.add_argument("--kit-dir", default=os.path.expanduser("~/ling33/kit"))
    p.add_argument("--out-dir", default="/var/tmp/models/ling33-runtime/w4a4_probe")
    p.set_defaults(func=cmd_patch)

    d = sub.add_parser("drive")
    d.add_argument("--url", default="http://127.0.0.1:8899")
    d.add_argument("--model", default="Ling-3.3-flash")
    d.add_argument("--num-prompts", type=int, default=64)
    d.add_argument("--seq-chars", type=int, default=8192)
    d.add_argument("--max-tokens", type=int, default=4)
    d.set_defaults(func=cmd_drive)

    m = sub.add_parser("merge")
    m.add_argument("--nodes", default="local,spark@10.73.0.1,spark2@10.73.0.2,spark4@10.73.0.4")
    m.add_argument("--remote-dir", default="/var/tmp/ling33-cache/ling33-w4a4")
    m.add_argument("--staging-dir", default="/var/tmp/ling33-cache/ling33-w4a4/merged")
    m.add_argument("--layers", default=",".join(str(i) for i in range(4, 64)))
    m.add_argument("--min-hits", type=int, default=8)
    m.add_argument("--margin", type=float, default=1.0)
    m.add_argument("--out", default="/var/tmp/ling33-cache/ling33-w4a4/input_scales.pt")
    m.set_defaults(func=cmd_merge)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
