"""Generate a standalone vLLM draft config without modifying upstream files."""
import json,sys,pathlib
root=pathlib.Path(sys.argv[1])
d=json.loads((root/'config.json').read_text())
c=d['text_config'].copy()
s=d['dspark_config']
assert s['architectures']==['LingV3ForCausalLMDSparkMLA']
assert [i for i,x in enumerate(c['layer_group_size']) if not x][-3:]==s['target_layer_ids']
ids=[i+1 for i in s['target_layer_ids']]
c.update(s)
for k in list(c):
 if k.endswith('swiglu_limit_list') or k.startswith('index_') or k in ('layer_types','quantization_config','auto_map'):c.pop(k)
c.update(target_depth=s['num_target_layers'],num_target_layers=len(ids),target_layer_ids=ids,eagle_aux_hidden_state_layer_ids=ids,target_hidden_size=c['hidden_size'],draft_vocab_size=c['vocab_size'],target_attn_input_strategy='mixed',dtype='bfloat16',enable_confidence_head=True)
pathlib.Path(sys.argv[2]).write_text(json.dumps(c,indent=2))
