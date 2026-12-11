#!/usr/bin/env bash
# Build a zero-copy symlink view: GLM-5.3 exlr8 v1.0 + kfly (drafter/, paired vocab, extra manifests). Runs on spark3.
set -eu
B=/var/tmp/models/glm-5.3-exlr8-v1.0
K=$(ls -d /var/tmp/models/glm-5.3-kfly-*)
O=/var/tmp/models/glm-5.3-exlr8-v1.0-kfly
rm -rf "$O"; mkdir -p "$O/dense" "$O/manifests"
for e in "$B"/*; do n=$(basename "$e"); case $n in dense|manifests) ;; *) ln -s "$e" "$O/$n";; esac; done
for e in "$B"/dense/*; do ln -s "$e" "$O/dense/$(basename "$e")"; done
rm "$O/dense/exlr8-vocab.safetensors"; ln -s "$K/dense/exlr8-vocab.safetensors" "$O/dense/exlr8-vocab.safetensors"
for e in "$B"/manifests/* "$K"/manifests/*; do ln -sf "$e" "$O/manifests/$(basename "$e")"; done
ln -s "$K/drafter" "$O/drafter"
echo "base vocab: $(sha256sum "$B/dense/exlr8-vocab.safetensors" | cut -c1-16)  (recipe base_sha256 cd658b391a5a3458)"
echo "kfly vocab: $(sha256sum "$K/dense/exlr8-vocab.safetensors" | cut -c1-16)  (recipe sha256 38813e1ae257e31d)"
ls "$O"; ls "$O/manifests" | tr '\n' ' '
