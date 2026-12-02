#!/usr/bin/env python3
"""Offline bit-exact verification of DeepSeek-V4.1 Engram disk_offload patch on vLLM 0.35.

Runs purely on CPU without allocating the 189 GiB Engram tables or claiming GPUs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

os.environ["DSV41_ENGRAM_DISK"] = "1"

from vllm.config.engram import EngramConfig
from vllm.model_executor.model_loader.weight_utils import _is_skipped_engram_disk_weight
from vllm.models.deepseek_v41.common.engram import DiskEngramTable, EngramLayout

MODEL_DIR = "/var/tmp/models/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"


def test_engram_config_gate() -> None:
    class _FakeHF:
        engram_layer_ids = [1, 14]

    cfg = EngramConfig(disk_offload=True)
    mc = SimpleNamespace(architecture="DeepseekV41ForCausalLM", hf_text_config=_FakeHF())
    cfg.verify_model_config(mc)
    print("PASS: EngramConfig(disk_offload=True).verify_model_config accepts DeepseekV41ForCausalLM")


def test_weight_skip_predicate() -> None:
    assert _is_skipped_engram_disk_weight("layers.1.engram.embed.weight")
    assert _is_skipped_engram_disk_weight("layers.14.engram.embed.scale")
    assert not _is_skipped_engram_disk_weight("layers.1.engram.wkv.weight")
    assert not _is_skipped_engram_disk_weight("layers.1.engram.q_weight")
    print("PASS: weight_utils _is_skipped_engram_disk_weight predicate")


def ref_dequant_rows(
    sf_w,
    sf_s,
    w_name: str,
    s_name: str,
    global_rows: list[int],
    owned_mask: list[bool],
    dim: int,
    block_size: int,
) -> torch.Tensor:
    w_slice = sf_w.get_slice(w_name)
    s_slice = sf_s.get_slice(s_name)
    sb = dim // block_size
    out = []
    for gr, own in zip(global_rows, owned_mask):
        if not own:
            out.append(torch.zeros((dim,), dtype=torch.bfloat16))
            continue
        wv = w_slice[gr : gr + 1].to(torch.float32).view(sb, block_size)
        sv_u8 = s_slice[gr : gr + 1].view(torch.uint8)
        scale = (sv_u8.to(torch.int32) << 23).view(torch.float32).view(sb, 1)
        out.append((wv * scale).reshape(dim).to(torch.bfloat16))
    return torch.stack(out, dim=0)


def test_disk_engram_parity() -> None:
    raw_cfg = json.loads(Path(MODEL_DIR, "config.json").read_text())
    text_cfg = dict(raw_cfg.get("text_config") or raw_cfg)
    if "quantization_config" in raw_cfg and "quantization_config" not in text_cfg:
        text_cfg["quantization_config"] = raw_cfg["quantization_config"]
    cfg = SimpleNamespace(**text_cfg)
    layout = EngramLayout.from_config(cfg)
    assert layout is not None
    assert not layout.packed_fp4, "Expected FP8 Engram tables in DeepSeek-V4.1-Flash-1017"

    idx = json.loads(Path(MODEL_DIR, "model.safetensors.index.json").read_text())["weight_map"]
    tp_size = 4
    n_hash_cols = layout.n_hash_cols
    part_cols = (n_hash_cols + tp_size - 1) // tp_size
    assert (tp_size - 1) * part_cols < n_hash_cols

    for lhi, layer_id in enumerate(layout.layer_ids):
        head_sizes = [p for order in layout.primes[lhi] for p in order]
        w_name = f"layers.{layer_id}.engram.embed.weight"
        s_name = f"layers.{layer_id}.engram.embed.scale"
        with (
            safe_open(os.path.join(MODEL_DIR, idx[w_name]), framework="pt") as sf_w,
            safe_open(os.path.join(MODEL_DIR, idx[s_name]), framework="pt") as sf_s,
        ):
            for tp_rank in range(tp_size):
                head_start = tp_rank * part_cols
                head_end = head_start + part_cols
                vocab_start = sum(head_sizes[:head_start])
                vocab_end = sum(head_sizes[:head_end])
                part_rows = vocab_end - vocab_start

                tbl = DiskEngramTable(
                    MODEL_DIR,
                    layer_id,
                    layout.head_dim,
                    32,
                    row_start=vocab_start,
                    num_rows=part_rows,
                    packed_fp4=layout.packed_fp4,
                )

                sample_global = [
                    vocab_start,
                    vocab_start + 17,
                    vocab_start + part_rows // 2,
                    vocab_start + 17,
                    vocab_end - 1,
                    -1,
                    max(0, vocab_start - 5) if vocab_start > 0 else vocab_end + 5,
                    vocab_end + 10 if vocab_end + 10 < tbl.w_shape[0] else 0,
                ]
                owned_mask = [(vocab_start <= g < vocab_end) for g in sample_global]
                rel = torch.tensor(
                    [(g - vocab_start if own else 0) for g, own in zip(sample_global, owned_mask)],
                    dtype=torch.int64,
                )
                owned = torch.tensor(owned_mask, dtype=torch.bool)
                got = tbl.gather_dequant(rel, owned)
                exp = ref_dequant_rows(sf_w, sf_s, w_name, s_name, sample_global, owned_mask, layout.head_dim, 32)
                if not torch.equal(got, exp):
                    max_diff = (got.float() - exp.float()).abs().max().item()
                    raise AssertionError(
                        f"Mismatch layer={layer_id} tp_rank={tp_rank}: max_diff={max_diff}"
                    )

                dead_rel = torch.zeros((16,), dtype=torch.int64)
                dead_own = torch.zeros((16,), dtype=torch.bool)
                dead_got = tbl.gather_dequant(dead_rel, dead_own)
                assert torch.equal(dead_got, torch.zeros((16, layout.head_dim), dtype=torch.bfloat16))

                print(f"PASS: layer={layer_id} tp_rank={tp_rank} rows=[{vocab_start}, {vocab_end}) bit-exact")


if __name__ == "__main__":
    test_engram_config_gate()
    test_weight_skip_predicate()
    test_disk_engram_parity()
    print("ALL OFFLINE ENGRAM DISK TESTS PASSED")
