set -eu
cd /var/tmp/models
mkdir Ling-3.3-flash-dspark-5f452e1
cd Ling-3.3-flash-dspark-5f452e1
curl -fsSL --retry 2 --max-time 1000 -o draft.part https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/resolve/5f452e1905d30e78829b2fb0b3bdd9ad461c80db/draft_model.safetensors
python3 - <<'PY'
import json,hashlib
h=hashlib.sha256()
zeros=0
with open('draft.part','rb') as f:
 head=json.loads(f.read(int.from_bytes(f.read(8),'little')))
 idx=json.load(open('../Ling-3.3-flash-dspark/draft_model.safetensors.index.json'))['weight_map']
 assert set(head)-{'__metadata__'}==set(idx)
 f.seek(0)
 while b:=f.read(4194304):
  h.update(b)
  zeros+=sum(b[i:i+4096]==bytes(4096) for i in range(0,len(b)-4095,4096))
print(h.hexdigest(),zeros,len(idx))
assert h.hexdigest()=='8a7fef9dfd2bd737b9d929c71ce2294cac2d09485349926809d681b9a5afa9a0' and zeros==0
PY
mv draft.part draft_model.safetensors
touch VERIFIED
