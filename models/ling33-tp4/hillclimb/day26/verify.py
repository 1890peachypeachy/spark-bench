import json,struct,hashlib,os
from pathlib import Path
base=Path('/var/tmp/models')
new=base/'Ling-3.3-flash-dspark-7516999'
old=base/'Ling-3.3-flash-dspark-5f452e1'
for f in ('config.json','draft_model.safetensors.index.json'):
 assert (new/f).read_bytes()==(base/'Ling-3.3-flash-dspark'/f).read_bytes()
index=json.loads((new/'draft_model.safetensors.index.json').read_text())
def scan(folder,expected):
 with (folder/'draft_model.safetensors').open('rb') as f:
  sha=hashlib.sha256()
  def read(n):
   x=f.read(n); assert len(x)==n
   sha.update(x); return x
  header=json.loads(read(struct.unpack('<Q',read(8))[0]))
  header.pop('__metadata__',None)
  assert set(header)==set(index['weight_map'])
  start=f.tell()
  hashes={}
  for name,t in sorted(header.items(),key=lambda x:x[1]['data_offsets'][0]):
   a,b=t['data_offsets']; assert f.tell()==a+start
   h=hashlib.sha256()
   for i in range(a,b,4194304):
    buf=read(min(b-i,4194304))
    assert buf.find(bytes(4096))<0,name
    h.update(buf)
   hashes[name]=(t['shape'],t['dtype'],h.hexdigest())
  assert f.tell()==start+index['metadata']['total_size'] and not f.read(1)
  assert sha.hexdigest()==expected
  return hashes
n=scan(new,'2381082eb6eac4383306cce5e212b566094504befdf6cc0510e68b8c6b1c2dbd')
o=scan(old,'8a7fef9dfd2bd737b9d929c71ce2294cac2d09485349926809d681b9a5afa9a0')
assert all(n[k][:2]==o[k][:2] for k in n)
diff=[k for k in n if n[k]!=o[k]]
print('changed',len(diff),'of',len(n),diff[:4])
(new/'VERIFIED').write_text(json.dumps({'changed':diff,'total':len(n)}))
