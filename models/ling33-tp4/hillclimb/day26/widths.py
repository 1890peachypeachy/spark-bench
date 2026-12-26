import ast,json
from pathlib import Path
from types import SimpleNamespace as NS
r=Path('/var/tmp/models/ling33-runtime')
d=NS(**json.loads((r/'draft.json').read_text()))
source=r/'pinned/vllm/v1/worker/gpu/spec_decode/dspark/ling_config.py'
tree=ast.parse(source.read_text())
loop=next(i for i in ast.walk(tree) if isinstance(i,ast.For) and 'block_size' in ast.unparse(i))
check=compile(ast.Module([loop],type_ignores=[]),str(source),'exec')
for k in (5,7,9):
 try:
  exec(check,dict(draft=d,depth=d.target_depth,ids=d.target_layer_ids,spec=NS(num_speculative_tokens=k),target=NS(get_hidden_size=lambda:d.hidden_size,get_vocab_size=lambda:d.vocab_size)))
  assert k==5
  print('width',k,'PASS')
 except ValueError as e:
  assert 'block_size' in str(e) and k!=5
  print(k,e)
