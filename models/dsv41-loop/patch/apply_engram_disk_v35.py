#!/usr/bin/env python3
"""Idempotent patcher enabling --engram-config '{"disk_offload":true}' for DeepSeek-V4.1 on vLLM 0.35+.

Saves .orig backups alongside each modified file on first run and always patches
from .orig so re-runs are clean and deterministic.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_VLLM_DIR = Path("/var/tmp/dsv41-loop/kit/.venv/lib/python3.12/site-packages/vllm")


def load_orig(path: Path) -> str:
    orig = path.with_suffix(path.suffix + ".orig")
    if not orig.exists():
        shutil.copy2(path, orig)
    return orig.read_text(encoding="utf-8")


def replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence of [{label}], found {count}")
    return src.replace(old, new, 1)


def patch_config_engram(vllm_dir: Path) -> Path:
    path = vllm_dir / "config" / "engram.py"
    src = load_orig(path)
    src = replace_once(
        src,
        '            if field != "ple_layer_ids" or not current_platform.is_cuda():\n'
        '                raise ValueError("disk_offload requires a Qwen4Exp model on CUDA")',
        '            if field not in ("ple_layer_ids", "engram_layer_ids") or not current_platform.is_cuda():\n'
        '                raise ValueError("disk_offload requires a Qwen4Exp or DeepseekV41 model on CUDA")',
        "config/engram.py disk_offload guard",
    )
    path.write_text(src, encoding="utf-8")
    return path


DISK_HELPER_CODE = """

_DSV41_ENGRAM_DISK = os.environ.get("DSV41_ENGRAM_DISK", "0") == "1"


class DiskEngramTable:
    \"\"\"Read DeepSeek-V4.1 Engram rows from safetensors shards on NVMe via preadv.

    Adapted from tonyd2wild/Tech2Wild DiskEngramTable (with rank row_start
    offset fix) for vLLM 0.35 on DGX Spark unified memory.
    \"\"\"

    def __init__(
        self,
        model_dir: str,
        layer_id: int,
        dim: int,
        block_size: int,
        row_start: int = 0,
        num_rows: int | None = None,
        packed_fp4: bool = False,
    ) -> None:
        import json as _json
        import struct as _struct
        from concurrent.futures import ThreadPoolExecutor as _Pool

        if packed_fp4:
            raise ValueError("DiskEngramTable does not support packed_fp4 Engram tables")
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(idx_path, encoding="utf-8") as f:
            weight_map = _json.load(f)["weight_map"]
        wname = f"layers.{layer_id}.engram.embed.weight"
        sname = f"layers.{layer_id}.engram.embed.scale"
        self.w_fd, self.w_off, self.w_shape = self._open(model_dir, weight_map[wname], wname, _struct, _json)
        self.s_fd, self.s_off, self.s_shape = self._open(model_dir, weight_map[sname], sname, _struct, _json)
        self.dim = dim
        self.row_bytes = dim
        self.sb = dim // block_size
        assert self.w_shape[1] == dim, (self.w_shape, dim)
        assert self.s_shape[1] == self.sb, (self.s_shape, self.sb)
        assert self.s_shape[0] == self.w_shape[0], (self.s_shape, self.w_shape)
        if num_rows is None:
            num_rows = self.w_shape[0] - row_start
        assert 0 <= row_start and row_start + num_rows <= self.w_shape[0], (
            row_start,
            num_rows,
            self.w_shape,
        )
        self.w_off += row_start * self.row_bytes
        self.s_off += row_start * self.sb
        self.row_start = row_start
        self.num_rows = num_rows
        self.threads = int(os.environ.get("DSV41_ENGRAM_DISK_THREADS", "32"))
        self.chunk = int(os.environ.get("DSV41_ENGRAM_DISK_CHUNK", "16"))
        self.pool = _Pool(max_workers=self.threads)
        logger.info(
            "Engram DISK mode: layer=%d rows=[%d, %d) from %s (off=%d) & %s (off=%d); threads=%d chunk=%d",
            layer_id,
            row_start,
            row_start + num_rows,
            weight_map[wname],
            self.w_off,
            weight_map[sname],
            self.s_off,
            self.threads,
            self.chunk,
        )

    @staticmethod
    def _open(model_dir: str, fname: str, tname: str, _struct, _json):
        path = os.path.join(model_dir, fname)
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except Exception:
            pass
        with open(path, "rb") as f:
            n = _struct.unpack("<Q", f.read(8))[0]
            hdr = _json.loads(f.read(n))
        meta = hdr[tname]
        start = meta["data_offsets"][0]
        return fd, 8 + n + start, tuple(meta["shape"])

    def _read_rows(self, fd: int, base: int, rel: list[int], row_bytes: int, buf) -> None:
        def work(lo: int, hi: int) -> None:
            for i in range(lo, hi):
                off = base + rel[i] * row_bytes
                view = buf[i * row_bytes : (i + 1) * row_bytes]
                got = 0
                while got < row_bytes:
                    n = os.preadv(fd, [view[got:]], off + got)
                    if n <= 0:
                        raise OSError("engram disk table: short read")
                    got += n

        n = len(rel)
        if n <= self.chunk:
            work(0, n)
            return
        futs = [self.pool.submit(work, lo, min(lo + self.chunk, n)) for lo in range(0, n, self.chunk)]
        for fut in futs:
            fut.result()

    def gather_dequant(self, rel: torch.Tensor, owned: torch.Tensor) -> torch.Tensor:
        \"\"\"rel: [R] int64 CPU local row ids; owned: [R] bool. Returns [R, dim] bf16 CPU.\"\"\"
        R = rel.numel()
        out_bf16 = torch.zeros((R, self.dim), dtype=torch.bfloat16)
        if R == 0 or not bool(owned.any()):
            return out_bf16
        owned_rows = rel[owned]
        uniq, inv = torch.unique(owned_rows, return_inverse=True)
        U = uniq.numel()
        w = torch.empty((U, self.dim), dtype=torch.uint8)
        s = torch.empty((U, self.sb), dtype=torch.uint8)
        uniq_l = uniq.tolist()
        self._read_rows(self.w_fd, self.w_off, uniq_l, self.dim, memoryview(w.numpy()).cast("B"))
        self._read_rows(self.s_fd, self.s_off, uniq_l, self.sb, memoryview(s.numpy()).cast("B"))
        vals = w.view(torch.float8_e4m3fn).to(torch.float32).view(U, self.sb, -1)
        scale = (s.to(torch.int32) << 23).view(torch.float32)
        deq = (vals * scale[:, :, None]).reshape(U, self.dim).to(torch.bfloat16)
        out_bf16[owned] = deq[inv]
        return out_bf16
"""


def patch_common_engram(vllm_dir: Path) -> Path:
    path = vllm_dir / "models" / "deepseek_v41" / "common" / "engram.py"
    src = load_orig(path)

    src = replace_once(
        src,
        "class ParallelEngramEmbedding(nn.Module):",
        DISK_HELPER_CODE + "\n\nclass ParallelEngramEmbedding(nn.Module):",
        "common/engram.py insert DiskEngramTable",
    )

    old_init_sig = """        use_thp: bool = False,
        packed_fp4: bool = False,
    ) -> None:
        super().__init__()
        assert head_sizes and all(size > 0 for size in head_sizes)
        assert sum(head_sizes) <= num_embeddings
        assert not packed_fp4 or dim % 2 == 0
        self.packed_fp4 = packed_fp4
        self.row_bytes = dim // 2 if packed_fp4 else dim
        self.cpu_offload = cpu_offload
        self.dp_shared_memory = dp_shared_memory
        self.use_thp = use_thp"""

    new_init_sig = """        use_thp: bool = False,
        packed_fp4: bool = False,
        disk_offload: bool = False,
        model_dir: str | None = None,
        layer_id: int | None = None,
    ) -> None:
        super().__init__()
        assert head_sizes and all(size > 0 for size in head_sizes)
        assert sum(head_sizes) <= num_embeddings
        assert not packed_fp4 or dim % 2 == 0
        self.packed_fp4 = packed_fp4
        self.row_bytes = dim // 2 if packed_fp4 else dim
        self.disk: DiskEngramTable | None = None
        use_disk = bool(disk_offload or _DSV41_ENGRAM_DISK)
        if use_disk:
            cpu_offload = False
            dp_shared_memory = False
            use_thp = False
        self.disk_offload = use_disk
        self.cpu_offload = cpu_offload
        self.dp_shared_memory = dp_shared_memory
        self.use_thp = use_thp"""

    src = replace_once(src, old_init_sig, new_init_sig, "common/engram.py __init__ sig")

    old_alloc_block = """        self._skip_layerwise_reload = self.cpu_offload and self.peer_rows == 0
        self._num_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count
        weight, scales = self._allocate_weights()"""

    new_alloc_block = """        self._skip_layerwise_reload = (self.cpu_offload or self.disk_offload) and self.peer_rows == 0
        self._num_sms = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count
        if self.disk_offload:
            weight_dtype = torch.uint8 if self.packed_fp4 else torch.float8_e4m3fn
            if torch.get_default_device().type == "meta":
                self.register_buffer("weight", torch.empty(1, self.row_bytes, dtype=weight_dtype), persistent=False)
                self.register_buffer("weight_scale_inv", torch.empty(1, dim // block_size, dtype=torch.uint8), persistent=False)
                return
            assert model_dir is not None and layer_id is not None
            self.disk = DiskEngramTable(
                model_dir,
                layer_id,
                dim,
                block_size,
                row_start=self.vocab_start_idx,
                num_rows=self.part_num_embeddings,
                packed_fp4=self.packed_fp4,
            )
            self.register_buffer("weight", torch.zeros(1, self.row_bytes, dtype=weight_dtype, device="cpu"), persistent=False)
            self.register_buffer("weight_scale_inv", torch.zeros(1, dim // block_size, dtype=torch.uint8, device="cpu"), persistent=False)
            logger.info(
                "Engram table DISK-backed: layer=%d rows=[%d, %d) (%.2f GiB not allocated)",
                layer_id,
                self.vocab_start_idx,
                self.vocab_end_idx,
                self.part_num_embeddings * (self.row_bytes + dim // block_size) / 1024**3,
            )
            return
        weight, scales = self._allocate_weights()"""

    src = replace_once(src, old_alloc_block, new_alloc_block, "common/engram.py disk_offload init")

    old_lookup = """        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        weight, scales = self._storage()"""

    new_lookup = """        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        if self.disk is not None:
            self._disk_lookup(indices, out)
            return
        weight, scales = self._storage()"""

    src = replace_once(src, old_lookup, new_lookup, "common/engram.py lookup branch")

    old_fwd = """    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        \"\"\"indices: [num_tokens, n_hash_cols] -> [num_tokens, n_hash_cols, dim]"""

    new_fwd = """    def _disk_lookup(self, indices: torch.Tensor, out: torch.Tensor) -> None:
        \"\"\"Host-side gather + dequant from disk, then copy into `out` ([T, local_heads, dim] bf16).\"\"\"
        if out.dtype == torch.uint8:
            raise ValueError("Disk-backed Engram tables do not support packed FP8 output")
        T = indices.shape[0]
        L = self.part_n_hash_cols
        ids = indices.detach().to("cpu", dtype=torch.int64)
        head_end = min(self.head_start + L, self.n_hash_cols)
        local = ids[:, self.head_start:head_end]
        if local.shape[1] < L:
            pad = torch.full((T, L - local.shape[1]), -1, dtype=torch.int64)
            local = torch.cat([local, pad], dim=1)
        rows = local.reshape(-1)
        owned = (rows >= self.vocab_start_idx) & (rows < self.vocab_end_idx)
        rel = torch.where(owned, rows - self.vocab_start_idx, torch.zeros_like(rows))
        assert self.disk is not None
        deq = self.disk.gather_dequant(rel, owned)
        out[:T].copy_(deq.view(T, L, self.dim))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        \"\"\"indices: [num_tokens, n_hash_cols] -> [num_tokens, n_hash_cols, dim]"""

    src = replace_once(src, old_fwd, new_fwd, "common/engram.py _disk_lookup")

    old_create = """        engram_config = get_current_vllm_config().engram_config
        assert engram_config is not None
        return ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload,
            dp_shared_memory=bool(engram_config.dp_shared_memory),
            use_thp=engram_config.use_thp,
            packed_fp4=layout.packed_fp4,
        )"""

    new_create = """        vllm_cfg = get_current_vllm_config()
        engram_config = vllm_cfg.engram_config
        assert engram_config is not None
        model_dir = vllm_cfg.model_config.model_weights or vllm_cfg.model_config.model
        return ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload,
            dp_shared_memory=bool(engram_config.dp_shared_memory),
            use_thp=engram_config.use_thp,
            packed_fp4=layout.packed_fp4,
            disk_offload=engram_config.disk_offload,
            model_dir=model_dir,
            layer_id=layout.layer_ids[layer_hash_index],
        )"""

    src = replace_once(src, old_create, new_create, "common/engram.py _create_embedding")

    path.write_text(src, encoding="utf-8")
    return path


def patch_nvidia_model(vllm_dir: Path) -> Path:
    path = vllm_dir / "models" / "deepseek_v41" / "nvidia" / "model.py"
    src = load_orig(path)
    old_block = """        engram_prefetch_stream = (
            torch.cuda.Stream()
            if self.engram_layout is not None
            and engram_config is not None
            and engram_config.cpu_offload
            else None
        )
        if (
            self.engram_layout is not None
            and engram_config is not None
            and engram_config.dp_shared_memory
        ):
            engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)

        if self.engram_layout is not None and engram_config and engram_config.use_thp:"""

    new_block = """        disk_offload = bool(engram_config is not None and engram_config.disk_offload)
        engram_prefetch_stream = (
            torch.cuda.Stream()
            if self.engram_layout is not None
            and engram_config is not None
            and engram_config.cpu_offload
            and not disk_offload
            else None
        )
        if (
            self.engram_layout is not None
            and engram_config is not None
            and engram_config.dp_shared_memory
            and not disk_offload
        ):
            engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)

        if self.engram_layout is not None and engram_config and engram_config.use_thp and not disk_offload:"""

    src = replace_once(src, old_block, new_block, "nvidia/model.py disk_offload guards")
    path.write_text(src, encoding="utf-8")
    return path


def patch_weight_utils(vllm_dir: Path) -> Path:
    path = vllm_dir / "model_executor" / "model_loader" / "weight_utils.py"
    src = load_orig(path)

    helper = """

def _is_skipped_engram_disk_weight(name: str) -> bool:
    return os.environ.get("DSV41_ENGRAM_DISK", "0") == "1" and name.endswith(
        (".engram.embed.weight", ".engram.embed.scale")
    )
"""
    src = replace_once(
        src,
        "from vllm.model_executor.model_loader.ep_weight_filter import (\n    should_skip_weight,\n)",
        "from vllm.model_executor.model_loader.ep_weight_filter import (\n    should_skip_weight,\n)" + helper,
        "weight_utils.py helper",
    )
    src = replace_once(
        src,
        "            for name, param in state_dict.items():\n"
        "                if not should_skip_weight(name, local_expert_ids):\n"
        "                    yield name, param",
        "            for name, param in state_dict.items():\n"
        "                if not should_skip_weight(name, local_expert_ids) and not _is_skipped_engram_disk_weight(name):\n"
        "                    yield name, param",
        "weight_utils.py eager skip",
    )
    src = replace_once(
        src,
        "                for name in f.keys():  # noqa: SIM118\n"
        "                    if should_skip_weight(name, local_expert_ids):\n"
        "                        continue\n"
        "                    state_dict[name] = f.get_tensor(name)",
        "                for name in f.keys():  # noqa: SIM118\n"
        "                    if should_skip_weight(name, local_expert_ids) or _is_skipped_engram_disk_weight(name):\n"
        "                        continue\n"
        "                    state_dict[name] = f.get_tensor(name)",
        "weight_utils.py torchao skip",
    )
    src = replace_once(
        src,
        "                for name in f.keys():  # noqa: SIM118\n"
        "                    if should_skip_weight(name, local_expert_ids):\n"
        "                        continue\n"
        "                    param = f.get_tensor(name)",
        "                for name in f.keys():  # noqa: SIM118\n"
        "                    if should_skip_weight(name, local_expert_ids) or _is_skipped_engram_disk_weight(name):\n"
        "                        continue\n"
        "                    param = f.get_tensor(name)",
        "weight_utils.py safe_open skip",
    )
    src = replace_once(
        src,
        "            for key in list(state_dict):\n"
        "                yield key, state_dict.pop(key)",
        "            for key in list(state_dict):\n"
        "                if _is_skipped_engram_disk_weight(key):\n"
        "                    state_dict.pop(key)\n"
        "                    continue\n"
        "                yield key, state_dict.pop(key)",
        "weight_utils.py mt skip",
    )
    path.write_text(src, encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-dir", type=Path, default=DEFAULT_VLLM_DIR)
    args = ap.parse_args()
    vllm_dir = args.vllm_dir.resolve()
    if not vllm_dir.is_dir():
        print(f"ERROR: vllm dir not found: {vllm_dir}", file=sys.stderr)
        return 2
    modified = [
        patch_config_engram(vllm_dir),
        patch_common_engram(vllm_dir),
        patch_nvidia_model(vllm_dir),
        patch_weight_utils(vllm_dir),
    ]
    for p in modified:
        print(f"PATCHED {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
