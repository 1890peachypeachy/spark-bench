set -euo pipefail
cd /var/tmp/models
mkdir Ling-3.3-flash-dspark-7516999
cd Ling-3.3-flash-dspark-7516999
base=https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/resolve/75169994ab632375fed7c84011b090390ab04abc
for f in config.json draft_model.safetensors.index.json draft_model.safetensors;do
 curl -fsSL --retry 3 -o "$f.part" "$base/$f"
 if [[ "$f" == draft_model.safetensors ]];then echo "2381082eb6eac4383306cce5e212b566094504befdf6cc0510e68b8c6b1c2dbd  $f.part"|sha256sum -c -;fi
 mv "$f.part" "$f"
done
echo FETCH_DONE
