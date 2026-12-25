"""Offline, zero-shot MathQA inference. Save choices only, never worked solutions or gold."""
import argparse,hashlib,json,re,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from fetch_math import ROOT,REV,valid
from prepare import load

OUT=Path('results/v4')
LIMIT=192
LETTERS='ABCDE'
def prompt(tok,problem,options):
    opts=re.sub(r'\b([a-e])\s*\)',lambda m:m[1].upper()+')',options)
    msgs=[dict(role='system',content='You are a helpful math assistant.'),
          dict(role='user',content=f'{problem}\n{opts}\nShow brief calculations, then finish with Answer: X where X is A, B, C, D or E.')]
    return tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)

def signature(ids):
    return hashlib.sha256(str((REV,LIMIT,ids)).encode()).hexdigest()

def cache(split,mode):
    return OUT/f'{split}_{mode}.jsonl'

def read(split,mode,inputs):
    path=cache(split,mode)
    found={}
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            i=r['id']
            assert r['key']==signature(inputs[i]) and i not in found
            found[i]=r
    return found

def pad(tok,batch):
    n=max(map(len,batch))
    assert n+LIMIT<=4096
    ids=torch.tensor([[tok.pad_token_id]*(n-len(b))+b for b in batch],device='cuda')
    return dict(input_ids=ids,attention_mask=ids.ne(tok.pad_token_id).long())

@torch.inference_mode()
def run(model,tok,split,mode,inputs,batch):
    prior=read(split,mode,inputs)
    todo=sorted(set(range(len(inputs)))-prior.keys(),key=lambda i:len(inputs[i]))
    choices=[tok.encode(' '+c,add_special_tokens=False) for c in LETTERS]
    assert all(len(c)==1 for c in choices)
    tokens=[c[0] for c in choices]
    start=time.monotonic()
    k=0
    while k<len(todo):
        size=min(batch,max(1,14500//(len(inputs[todo[k]])+(LIMIT if mode=='reason' else 0))))
        idx=todo[k:k+size]
        base=[inputs[i] for i in idx]
        lengths=[0]*len(idx)
        work=['']*len(idx)
        if mode=='reason':
            x=pad(tok,base)
            y=model.generate(**x,max_new_tokens=LIMIT,do_sample=False,use_cache=True,
                             pad_token_id=tok.pad_token_id)[:,x['input_ids'].size(1):].tolist()
            lengths=[sum(t!=tok.pad_token_id for t in seq) for seq in y]
            work=[re.split(r'(?i)\banswer\s*:',s,maxsplit=1)[0].strip() for s in tok.batch_decode(y,skip_special_tokens=True)]
        final=[p+tok.encode((w+'\n' if w else '')+'Answer:',add_special_tokens=False) for p,w in zip(base,work)]
        # The model sees the same answer prefix and choice constraint in both arms.
        scores=[]
        for j in range(0,len(idx),24):
            logits=model(**pad(tok,final[j:j+24]),use_cache=False,logits_to_keep=1).logits
            scores.extend(logits[:,-1,tokens].float().softmax(-1).cpu().tolist())
        with cache(split,mode).open('a') as f:
            for i,p,n in zip(idx,scores,lengths):
                r=dict(id=i,key=signature(inputs[i]),pred=LETTERS[p.index(max(p))].lower(),probs=p,generated=n)
                print(json.dumps(r),file=f)
        k+=len(idx)
        if k==len(idx) or k//250!=(k-len(idx))//250 or k==len(todo):
            print(split,mode,k,len(todo),round(time.monotonic()-start,1),'s',round(torch.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--jobs',nargs='+',default=['test_direct','train_direct','dev_direct','test_reason'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    assert valid(), 'Run python3 fetch_math.py first'
    tok=AutoTokenizer.from_pretrained(ROOT,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to('cuda')
    train,dev,test=load()
    for job in args.jobs:
        split,mode=job.split('_')
        assert mode in ('direct','reason')
        raw={'test':test,'dev':dev,'train':train[-6000:]}[split]
        inputs=[prompt(tok,q['Problem'],q['options']) for q in raw]
        run(model,tok,split,mode,inputs,args.batch)
