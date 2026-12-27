"""Re-decode all questions; keep a matched 768-token replay."""
import json,re,time

import torch
from tutor.prepare import load
from tutor.qwen.download import valid
from tutor.qwen.prompts import LETTERS, prompt
from tutor.qwen.runtime import load_model, load_tokenizer
from experiments.common import sample
from experiments.v4.cache import pad
from experiments.v4.config import OUT

LIMITS=(768,1024,1536,2048)
PATH=OUT/'full_long_v5.jsonl'

def old():
    records=list(map(json.loads,(OUT/'budget.jsonl').read_text().splitlines()))
    assert [r['id'] for r in records]==sample()
    return records

@torch.inference_mode()
def main():
    ids=[r['id'] for r in old()]
    assert len(ids)==256 and valid()
    prior=list(map(json.loads,PATH.read_text().splitlines())) if PATH.exists() else []
    assert [r['id'] for r in prior]==ids[:len(prior)] and len(prior)%16==0
    tok=load_tokenizer()
    model=load_model()
    src=load()[2]
    tokens=[tok.encode(' '+c,add_special_tokens=False)[0] for c in LETTERS]
    for k in range(len(prior),256,16):
        idx=ids[k:k+16]
        base=[prompt(tok,src[i]['Problem'],src[i]['options']) for i in idx]
        assert max(map(len,base))+max(LIMITS)+8<4096
        x=pad(tok,base)
        start=time.monotonic()
        y=model.generate(**x,max_new_tokens=max(LIMITS),do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)[:,x['input_ids'].size(1):].tolist()
        eos=set(model.generation_config.eos_token_id)
        rec=[dict(id=i,end=next((j+1 for j,t in enumerate(v) if t in eos),0)) for i,v in zip(idx,y)]
        print('Generation seconds',round(time.monotonic()-start,1),flush=True)
        for limit in LIMITS:
            for r,p,v in zip(rec,base,y):
                if limit>768 and 0<r['end']<=prev:
                    r[str(limit)]=r[str(prev)]
                    continue
                s=tok.decode(v[:limit],skip_special_tokens=True)
                w=re.split(r'(?i)\banswer\s*:',s,maxsplit=1)[0].strip()
                final=p+tok.encode((w+'\n' if w else '')+'Answer:',add_special_tokens=False)
                logits=model(**pad(tok,[final]),use_cache=False,logits_to_keep=1).logits
                r[str(limit)]=LETTERS[logits[0,-1,tokens].argmax().item()].lower()
            prev=limit
        with PATH.open('a') as f:
            for r in rec:print(json.dumps(r),file=f)
        print('Replay complete',k+len(idx),flush=True)
if __name__=='__main__':main()
