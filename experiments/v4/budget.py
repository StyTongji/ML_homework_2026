"""Exploratory paired decoding-budget audit on a pre-sampled subset. Keep the same prompt."""
import json,re
import numpy as np

import torch
from tutor.prepare import load
from tutor.qwen.download import valid
from tutor.qwen.prompts import LETTERS, prompt
from tutor.qwen.runtime import load_model, load_tokenizer
from tutor.records import write
from tutor.routing import route
from tutor.scheduler import rows
from experiments.common import SEEDS, sample
from experiments.v3.policy import net_for
from experiments.v4.cache import pad
from experiments.v4.config import DOC, OUT


@torch.inference_mode()
def infer():
    assert valid()
    tok=load_tokenizer()
    model=load_model()
    src=load()[2]
    path=OUT/'budget.jsonl'
    prior={json.loads(l)['id'] for l in path.read_text().splitlines()} if path.exists() else set()
    tokens=[tok.encode(' '+c,add_special_tokens=False)[0] for c in LETTERS]
    todo=[i for i in sample() if i not in prior]
    for start in range(0,len(todo),64):
        idx=todo[start:start+64]
        base=[prompt(tok,src[i]['Problem'],src[i]['options']) for i in idx]
        x=pad(tok,base)
        y=model.generate(**x,max_new_tokens=768,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)[:,x['input_ids'].size(1):].tolist()
        rec=[dict(id=i) for i in idx]
        for limit in [192,768]:
            seq=[v[:limit] for v in y]
            work=[re.split(r'(?i)\banswer\s*:',s,maxsplit=1)[0].strip() for s in tok.batch_decode(seq,skip_special_tokens=True)]
            final=[p+tok.encode((w+'\n' if w else '')+'Answer:',add_special_tokens=False) for p,w in zip(base,work)]
            pred=[]
            for j in range(0,len(idx),12):
                logits=model(**pad(tok,final[j:j+12]),use_cache=False,logits_to_keep=1).logits
                pred.extend(logits[:,-1,tokens].argmax(-1).tolist())
            for r,v,b in zip(rec,seq,pred):
                r['pred'+str(limit)]=LETTERS[b].lower()
                r['eos'+str(limit)]=int(any(t in model.generation_config.eos_token_id for t in v))
        with path.open('a') as f:
            for r in rec:print(json.dumps(r),file=f)
        print('budget',start+len(idx),flush=True)

def summarize():
    rs=list(map(json.loads,(OUT/'budget.jsonl').read_text().splitlines()))
    assert sorted(r['id'] for r in rs)==sorted(sample())
    data=rows('testv3')
    sub=[data[r['id']] for r in rs]
    gold=np.array([r['gold'] for r in sub])
    baseline=np.array([[r['pred'] for r in route(sub,net_for('new','dueling',s),'mask')] for s in SEEDS])
    table=[]
    for limit in ['192','768']:
        pred=np.array([r['pred'+limit] for r in rs])
        table.append(dict(n=len(rs),limit=limit,finished=sum(r['eos'+limit] for r in rs),
                          qwen=100*(pred==gold).mean(),base=100*(baseline==gold).mean(),
                          hybrid=100*(np.where(baseline=='',pred,baseline)==gold).mean()))
    write(DOC/'budget.csv',table)
    print(table)

if __name__=='__main__':
    torch.set_num_threads(2)
    infer()
    summarize()
