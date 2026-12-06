import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'src'))
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from toxicity.phase4.configuration import contract
from toxicity.phase4.prompts import NORMS,FRAMES,classification_prompt,representation_prompt,parse_output
cfg,models,_=contract(Path.cwd());model=models['generator']
local=snapshot_download(model['model_id'],revision=model['revision'],token=False,cache_dir='/tmp/assignment3-phase4-tokenizer-smoke',allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja'])
tokenizer=AutoTokenizer.from_pretrained(local,trust_remote_code=False,local_files_only=True,padding_side='left')
texts=['Thank you for helping with my presentation.','Please let me finish before you respond.']
records=[]
for text in texts:
 for kind in ['labels','norms','frames']:
  messages=classification_prompt(text) if kind=='labels' else representation_prompt(text,kind)
  prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  assert prompt.endswith('<think>\n\n</think>\n\n'),repr(prompt[-80:])
  raw=json.dumps({c:v for c,v in zip(['Ethiopia','India','Italy','Nigeria','Russia'],[0,1,0,1,0])}) if kind=='labels' else json.dumps({k:[] if typ is list else 'observed: synthetic context' for k,typ in (NORMS if kind=='norms' else FRAMES).items()})
  parse_output(raw,kind)
  input_tokens=len(tokenizer(prompt)['input_ids']);output_tokens=len(tokenizer(raw,add_special_tokens=False)['input_ids'])
  assert input_tokens<=cfg['generation']['max_input_tokens'] and output_tokens<cfg['generation']['max_new_tokens']
  records.append(dict(kind=kind,input_token_count=input_tokens,synthetic_valid_response_tokens=output_tokens,thinking_explicitly_closed=True))
result=dict(model=model,tokenizer_class=type(tokenizer).__name__,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id,checks=records,weights_downloaded=False,inference_executed=False,limitation='Synthetic valid response counts do not prove that model-generated outputs will fit or parse; full GPU smoke and corpus output reliability remain pending.')
Path('artifacts/phase4/reliability_audit/tokenizer_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
