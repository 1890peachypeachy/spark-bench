from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest as C
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest as R
for level,n in [('low',1024),('medium',2048),('high',4096),('none',None)]:
 for req in [C(model='ling',messages=[dict(role='user',content='a')],reasoning_effort=level),R(model='ling',input='a',reasoning={'effort':level})]:
  assert req.thinking_token_budget==n
  if level=='none':assert req.chat_template_kwargs['enable_thinking'] is False
  print('PASS',type(req).__name__,level,n,flush=True)
from vllm.engine.arg_utils import EngineArgs
e=EngineArgs(model='/models/Ling-3.3-flash-NVFP4',tensor_parallel_size=4,nnodes=4,node_rank=0,distributed_executor_backend='mp',max_model_len=262144,max_num_seqs=8,gpu_memory_utilization=.84,moe_backend='marlin',kv_cache_dtype='fp8',trust_remote_code=False,compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'},speculative_config={'method':'dspark','model':'/models/Ling-3.3-flash-dspark','num_speculative_tokens':5,'attention_backend':'TRITON_MLA','enable_adaptive_verification':False})
cfg=e.create_engine_config()
print('PASS',cfg.model_config.architecture,cfg.speculative_config)
draft=cfg.speculative_config.draft_model_config
assert draft.architectures==['LingV3ForCausalLMDSparkMLA'],draft.architectures
print('DRAFT_OK',draft.architectures,draft.hf_config.target_layer_ids)
