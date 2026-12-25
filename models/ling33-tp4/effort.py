"""Apply to an extracted dev872 wheel only. Mirror Ling 3.2 budgets on both APIs."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/'vllm/entrypoints/openai'
for api, cls, effort in [('chat_completion','ChatCompletionRequest','self.reasoning_effort'),('responses','ResponsesRequest','getattr(self.reasoning,"effort",None)')]:
 p=root/api/'protocol.py'
 src=p.read_text()
 marker=f'class {cls}(OpenAIBaseModel):'
 assert src.count(marker)==1
 if 'ling33_budget' in src: continue
 src=src.replace(marker,marker+f'''
    @model_validator(mode="after")
    def ling33_budget(self):
        effort = {effort}
        kwargs = dict(self.chat_template_kwargs or {{}})
        if effort == "none":
            kwargs["enable_thinking"] = False
            object.__setattr__(self,"chat_template_kwargs",kwargs)
        elif kwargs.get("enable_thinking",True) and self.thinking_token_budget is None:
            cap = {{"minimal":512,"low":1024,"medium":2048,"high":4096,"xhigh":16384}}.get(effort)
            if cap is not None:
                object.__setattr__(self,"thinking_token_budget",cap)
        return self
''')
 compile(src,str(p),'exec')
 p.write_text(src)
