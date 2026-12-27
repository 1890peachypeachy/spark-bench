import hashlib, json, os, struct, sys
from pathlib import Path
import torch

SRC = Path("/models/Ling-3.3-flash-dspark-7516999/draft_model.safetensors")
DST_DIR = Path("/models/Ling-3.3-flash-dspark-7516999-fp8")
DST = DST_DIR / "draft_model.safetensors"
TMP = DST_DIR / "draft_model.safetensors.part"
BLOCK = 128
FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0

def is_quant_target(name: str, shape: list[int], dtype: str) -> bool:
    if dtype != "BF16" or len(shape) != 2:
        return False
    if shape[0] % BLOCK != 0 or shape[1] % BLOCK != 0:
        return False
    return name.endswith((".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"))

def quantize_block_fp8(t_bf16: torch.Tensor):
    m, n = t_bf16.shape
    bm, bn = m // BLOCK, n // BLOCK
    x = t_bf16.float().view(bm, BLOCK, bn, BLOCK)
    amax = x.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale_inv = (amax / FP8_MAX).to(torch.float32)  # (bm, bn)
    q = (x / scale_inv[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(m, n).contiguous(), scale_inv.contiguous()

with SRC.open("rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    in_hdr = json.loads(f.read(hlen))
    data_start = f.tell()

meta = in_hdr.pop("__metadata__", {})
ordered = sorted(in_hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])

# Pass 1: compute output header + offsets deterministically
out_hdr = {"__metadata__": {"format": "pt", "quant": "block_fp8_128x128_moe_only"}}
offset = 0
quant_count = 0
keep_count = 0
for name, info in ordered:
    shape, dtype = info["shape"], info["dtype"]
    if is_quant_target(name, shape, dtype):
        q_bytes = shape[0] * shape[1]  # F8_E4M3 = 1 byte
        out_hdr[name] = {"dtype": "F8_E4M3", "shape": shape, "data_offsets": [offset, offset + q_bytes]}
        offset += q_bytes
        s_shape = [shape[0] // BLOCK, shape[1] // BLOCK]
        s_bytes = s_shape[0] * s_shape[1] * 4  # F32 = 4 bytes
        out_hdr[name + "_scale_inv"] = {"dtype": "F32", "shape": s_shape, "data_offsets": [offset, offset + s_bytes]}
        offset += s_bytes
        quant_count += 1
    else:
        a, b = info["data_offsets"]
        nbytes = b - a
        out_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        keep_count += 1

hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
# Pad header to 8-byte alignment
pad = (-len(hdr_bytes)) % 8
if pad:
    hdr_bytes += b" " * pad

sha = hashlib.sha256()
with SRC.open("rb") as fin, TMP.open("wb") as fout:
    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    fout.write(prefix)
    sha.update(prefix)
    for name, info in ordered:
        a, b = info["data_offsets"]
        fin.seek(data_start + a)
        raw = fin.read(b - a)
        assert len(raw) == b - a
        if is_quant_target(name, info["shape"], info["dtype"]):
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(*info["shape"])
            q, s = quantize_block_fp8(t)
            qb = q.view(torch.uint8).numpy().tobytes()
            sb = s.numpy().tobytes()
            fout.write(qb); sha.update(qb)
            fout.write(sb); sha.update(sb)
        else:
            fout.write(raw); sha.update(raw)

os.replace(TMP, DST)
digest = sha.hexdigest()
index = {
    "metadata": {"total_size": offset},
    "weight_map": {k: "draft_model.safetensors" for k in out_hdr if k != "__metadata__"},
}
(DST_DIR / "draft_model.safetensors.index.json").write_text(json.dumps(index, indent=2))
(DST_DIR / "VERIFIED").write_text(json.dumps({
    "source": str(SRC),
    "sha256": digest,
    "quant_tensors": quant_count,
    "kept_tensors": keep_count,
    "total_bytes": offset,
}, indent=2))
print(f"FP8_DRAFT_OK quant={quant_count} kept={keep_count} size={DST.stat().st_size/1e9:.2f}GB sha256={digest[:16]}")
