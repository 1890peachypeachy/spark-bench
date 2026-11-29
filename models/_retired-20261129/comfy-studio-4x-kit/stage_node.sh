#!/bin/bash
# Stage the studio files on spark1, spark4 (and anywhere else with no studio tree) from spark2 over the CX7 fabric.
# Per node: (1) the recipe's model set, (2) the ComfyUI image, (3) launcher + guard + extra_model_paths.
# NOTE: remote paths are literal (/home/spark2/...), never $HOME -- $HOME expands on THIS node, which made the
# first run look for /home/spark4/comfy-models on the sender side and die with a broken pipe.
set -u
HEAD=spark2@10.73.0.2
HEADDIR=/home/spark2
T=/var/tmp/comfy
IMG=spark-comfy:v0.38.1
exec >> "$HOME/comfy-stage.log" 2>&1
echo "=== stage $(hostname) $(date -u +%FT%TZ) ==="
mkdir -p $T/models/{diffusion_models,text_encoders,vae,loras} $T/h3/{diffusion_models,text_encoders,vae,loras} \
         $T/yue2/checkpoints $T/data/{output,input,user} $T/studio

fetch() {  # fetch <remote-abs-path> <local-dest>
  [ -s "$2" ] && { echo "have $2"; return 0; }
  rsync -a --info=progress2 "$HEAD:$1" "$2.part" && mv "$2.part" "$2" || { echo "FAIL $1"; return 1; }
}

# 1. the picture + video files the recipe's graphs name (67 GB total)
for f in diffusion_models/qwen_image_2.1_int8_convrot.safetensors \
         diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
         text_encoders/qwen3vl_8b_int8_convrot.safetensors \
         vae/qwen_image_2.1_vae_bf16.safetensors; do
  fetch "$HEADDIR/comfy-models/$f" "$T/models/$f" || exit 1
done
for f in diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
         text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
         vae/minimax_h3_video_vae_fp16.safetensors \
         vae/minimax_h3_audio_vae_fp32.safetensors; do
  fetch "$HEADDIR/video-models/minimax-h3/$f" "$T/h3/$f" || exit 1
done

# 2. the image over the fabric (~27 GB). The source must be a node that ACTUALLY has this tag: spark2 keeps only
# spark-comfy:m-fd7639f4, so a hardcoded spark2 made `docker save` fail and the pipe handed docker load an empty
# stream ("invalid archive: does not contain a manifest.json") — the old `|| { FAIL }` never fired because it read
# docker load's status, not the save's. Candidates are tried in order; the transfer now fails loudly.
if ! docker image inspect $IMG >/dev/null 2>&1; then
  IMG_SRC=""
  for h in "${IMG_SRC_OVERRIDE:-}" $HEAD spark3@10.73.0.3 spark@10.73.0.1; do
    [ -n "$h" ] || continue
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$h" "docker image inspect $IMG >/dev/null 2>&1" 2>/dev/null && { IMG_SRC=$h; break; }
  done
  [ -n "$IMG_SRC" ] || { echo "FAIL image: $IMG is on none of: $HEAD spark3@10.73.0.3 spark@10.73.0.1 (reachable from $(hostname))"; exit 1; }
  echo "image $IMG from $IMG_SRC"
  set -o pipefail
  ssh -o BatchMode=yes "$IMG_SRC" "docker save $IMG" | docker load || { echo "FAIL image: save from $IMG_SRC failed (empty stream or no manifest)"; exit 1; }
  set +o pipefail
fi

# 3. launcher + guard + extra_model_paths
cp $HOME/studio-tools/up.sh $HOME/studio-tools/h3_guard.sh $HOME/studio-tools/start_guard.sh $T/studio/
chmod +x $T/studio/*.sh
cp /tmp/extra_model_paths.yaml $T/ 2>/dev/null || true
echo "=== staged $(hostname) $(date -u +%FT%TZ) ==="
du -sh $T/models $T/h3
