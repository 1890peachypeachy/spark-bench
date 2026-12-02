#!/usr/bin/env bash
# VERBATIM from jasontitus/dsv41-loop-eval run_sparks_vllm_cluster.sh@cc43112 (NODE_SETUP_SH heredoc). Do not edit; re-extract on upstream sync.
# args: KIT_DIR VLLM_LOOP_SRC PREFER_EXISTING_RAY
set -euo pipefail
KIT_DIR="$1"
VLLM_LOOP_SRC="$2"
PREFER_EXISTING_RAY="${3:-0}"

export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$PATH"

# If joining an ALREADY-running Ray cluster, install dsv41_loop into the SAME Python env running `ray`!
if [ "$PREFER_EXISTING_RAY" = "1" ] && command -v ray >/dev/null 2>&1; then
  RAY_PY="$(head -n 1 "$(command -v ray)" | sed 's/^#!//' | awk '{print $1}')"
  if [ -x "$RAY_PY" ]; then
    "$RAY_PY" -m pip install -q --no-deps -e "$VLLM_LOOP_SRC" || uv pip install -q --python "$RAY_PY" --no-deps -e "$VLLM_LOOP_SRC"
    VENV_DIR="$(cd "$(dirname "$RAY_PY")/.." && pwd)"
    echo "$VENV_DIR" > "$KIT_DIR/.active_venv"
  fi
fi

if [ ! -f "$KIT_DIR/.active_venv" ]; then
  VENV="$KIT_DIR/.venv"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH="$HOME/.local/bin:$PATH"
  fi
  [ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
  . "$VENV/bin/activate"
  if ! python -c "import vllm, ray" >/dev/null 2>&1; then
    ARCH="$(uname -m)"
    if [ "$ARCH" = "aarch64" ]; then
      uv pip install -q --prerelease=allow \
        "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
        --extra-index-url https://wheels.vllm.ai/nightly/cu130 \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
      || uv pip install -q --prerelease=allow \
        "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
        --extra-index-url https://wheels.vllm.ai/nightly
    else
      uv pip install -q --prerelease=allow \
        "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
        --extra-index-url https://wheels.vllm.ai/nightly
    fi
    uv pip install -q --prerelease=allow "flashinfer-cubin" --extra-index-url https://wheels.vllm.ai/nightly 2>/dev/null || true
  fi
  if ! nvcc --version 2>/dev/null | grep -qE 'release (12\.9|1[3-9]\.)'; then
    uv pip install -q "nvidia-cuda-nvcc>=12.9" "nvidia-cuda-runtime>=12.9" "nvidia-cuda-cccl>=13.0" 2>/dev/null \
      || uv pip install -q "nvidia-cuda-nvcc-cu12>=12.9" "nvidia-cuda-runtime-cu12>=12.9" 2>/dev/null || true
  fi
  uv pip install -q --no-deps -e "$VLLM_LOOP_SRC"
  echo "$VENV" > "$KIT_DIR/.active_venv"
fi

ACTIVE_VENV="$(cat "$KIT_DIR/.active_venv")"
PY="$ACTIVE_VENV/bin/python"

# Assemble clean CUDA_HOME (with nvcc >= 12.9 & unversioned libcudart.so) if /usr/local/cuda lacks either
if [ -x /usr/local/cuda/bin/nvcc ] && /usr/local/cuda/bin/nvcc --version | grep -qE 'release (12\.9|1[3-9]\.)' \
  && { [ -e /usr/local/cuda/lib64/libcudart.so ] || [ -e /usr/local/cuda/targets/sbsa-linux/lib/libcudart.so ]; }; then
  echo "/usr/local/cuda" > "$KIT_DIR/.cuda_home"
else
  "$PY" - "$KIT_DIR/.cuda_home_dir" <<'PYC'
import pathlib, shutil, site, subprocess, sys
ch = pathlib.Path(sys.argv[1])
if ch.exists(): shutil.rmtree(ch)
for s in ("bin", "include", "lib64"): (ch / s).mkdir(parents=True, exist_ok=True)
(ch / "lib").symlink_to("lib64")
roots, nvcc_roots = [], []
for sp in site.getsitepackages():
    nv = pathlib.Path(sp) / "nvidia"
    if not nv.is_dir(): continue
    for nb in sorted(nv.rglob("bin/nvcc"), reverse=True): nvcc_roots.append(nb.parent.parent)
    for d in sorted(nv.iterdir()):
        if d.is_dir():
            roots.append(d)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and sub.name not in ("bin", "include", "lib", "lib64", "nvvm", "share"):
                    roots.append(sub)
def merge(src, dst, copy_files=False):
    if not src.is_dir(): return
    for it in src.rglob("*"):
        t = dst / it.relative_to(src)
        if it.is_dir(): t.mkdir(parents=True, exist_ok=True)
        elif not t.exists() and not t.is_symlink():
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(it, t) if (copy_files and not it.is_symlink()) else t.symlink_to(it.resolve())
for r in nvcc_roots + [x for x in roots if x not in nvcc_roots]:
    merge(r / "bin", ch / "bin", copy_files=True)
    if (r / "nvvm").is_dir() and not (ch / "nvvm").exists(): (ch / "nvvm").symlink_to((r / "nvvm").resolve())
    merge(r / "include", ch / "include")
    merge(r / "lib", ch / "lib64")
    merge(r / "lib64", ch / "lib64")
sys_cuda = pathlib.Path("/usr/local/cuda")
if not (ch / "bin/nvcc").exists() and (sys_cuda / "bin/nvcc").exists():
    merge(sys_cuda / "bin", ch / "bin", copy_files=True)
    if (sys_cuda / "nvvm").is_dir() and not (ch / "nvvm").exists(): (ch / "nvvm").symlink_to((sys_cuda / "nvvm").resolve())
    merge(sys_cuda / "include", ch / "include")
    merge(sys_cuda / "targets/sbsa-linux/include", ch / "include")
    merge(sys_cuda / "lib64", ch / "lib64")
    merge(sys_cuda / "targets/sbsa-linux/lib", ch / "lib64")
for hdr in ("cuda.h", "cudaProfiler.h"):
    for inc in (sys_cuda / "include", sys_cuda / "targets/sbsa-linux/include"):
        if (inc / hdr).is_file() and not (ch / "include" / hdr).exists():
            (ch / "include" / hdr).symlink_to((inc / hdr).resolve())
for st_dir in (sys_cuda / "lib64/stubs", sys_cuda / "targets/sbsa-linux/lib/stubs"):
    if st_dir.is_dir() and not (ch / "lib64/stubs").exists():
        (ch / "lib64/stubs").symlink_to(st_dir.resolve())
for sp in site.getsitepackages():
    tlib = pathlib.Path(sp) / "torch/lib"
    if tlib.is_dir():
        for f in tlib.glob("libcudart.so*"):
            if not (ch / "lib64" / f.name).exists(): (ch / "lib64" / f.name).symlink_to(f.resolve())
for so_ver in sorted((ch / "lib64").glob("lib*.so.*")):
    bl = ch / "lib64" / (so_ver.name.split(".so.")[0] + ".so")
    if not bl.exists() and not bl.is_symlink(): bl.symlink_to(so_ver.name)
PYC
  echo "$KIT_DIR/.cuda_home_dir" > "$KIT_DIR/.cuda_home"
fi

# Quick plugin entry-point verification
"$PY" -c 'import importlib.metadata, vllm.models.deepseek_v41.nvidia.model; assert any(e.name=="dsv41_loop" for e in importlib.metadata.entry_points(group="vllm.general_plugins"))'
