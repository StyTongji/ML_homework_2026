"""One shared greedy trajectory per MathQA item. Persist only constrained predictions and lengths."""
import argparse,hashlib,json,re,time
from pathlib import Path
import numpy as np
import torch
from qwen_v4 import AutoTokenizer,AutoModelForCausalLM,load,prompt,ROOT,REV,valid,LETTERS
from decode_v6 import Slots

OUT=Path('results/v6')
CAPS=(512,768,1536)
BLOCK=16
SIZES={'train':2048,'dev':1024,'test':2985}
def selection(split):
    n={'train':6000,'dev':4475,'test':2985}[split]
    return np.random.default_rng({'train':621,'dev':622,'test':623}[split]).permutation(n)[:SIZES[split]].tolist()

def fingerprint(p):
    return hashlib.sha256(str((REV,CAPS,p,'slots-v1')).encode()).hexdigest()

def read(split,ps):
    path=OUT/(split+'.jsonl')
    found={}
    if path.exists():
        for line in path.read_text().splitlines():
            x=json.loads(line)
            i=x['id']
            assert i not in found and x['key']==fingerprint(ps[i])
            found[i]=x
    return found

def truncate(seq,eos):
    for i,t in enumerate(seq[:max(CAPS)]):
        if t in eos:return seq[:i+1],True
    return seq[:max(CAPS)],False

def score(model,tok,ps,done):
    tokens=[tok.encode(' '+c,add_special_tokens=False) for c in LETTERS]
    assert all(len(v)==1 for v in tokens)
    ids=[v[0] for v in tokens]
    work=[]
    rec={}
    for i,seq,finished in done:
        rec[i]=dict(id=i,key=fingerprint(ps[i]),length=len(seq),eos=finished)
        for cap in CAPS:
            s=tok.decode(seq[:cap],skip_special_tokens=True)
            text=re.split(r'(?i)\banswer\s*:',s,maxsplit=1)[0].strip()
            final=ps[i]+tok.encode((text+'\n' if text else '')+'Answer:',add_special_tokens=False)
            work.append((len(final),i,cap,final))
            if len(seq)<=cap:break
    work.sort()
    while work:
        n=min(12,len(work))
        while n>1 and n*work[n-1][0]>4100:n-=1
        block,work=work[:n],work[n:]
        m=block[-1][0]
        x=torch.tensor([p+[0]*(m-len(p)) for _,_,_,p in block],device=model.device)
        lengths=torch.tensor([l-1 for l,_,_,_ in block],device=model.device)
        z=model.model(input_ids=x,use_cache=False).last_hidden_state[torch.arange(n,device=model.device),lengths]
        probs=model.lm_head(z)[:,ids].float().softmax(-1).tolist()
        for (_,i,cap,_),p in zip(block,probs):
            rec[i][str(cap)]={'pred':LETTERS[p.index(max(p))].lower(),'p':p}
    for r in rec.values():
        for lo,hi in zip(CAPS,CAPS[1:]):
            if str(hi) not in r:r[str(hi)]=r[str(lo)]
    return list(rec.values())

def run(split,source,model,tok,slots):
    idx=selection(split)
    ps={i:prompt(tok,source[i]['Problem'],source[i]['options']) for i in idx}
    stream(split,ps,model,tok,slots,score)

def stream(split,ps,model,tok,slots,score_fn):
    idx=list(ps)
    prior=read(split,ps)
    todo=[i for i in idx if i not in prior][::-1]
    if not todo:return
    assert max(map(len,ps.values()))+max(CAPS)+BLOCK<=slots.capacity
    start=time.monotonic()
    active={}
    ready=[]
    count=len(prior)
    mark=count//256
    first=True
    generated=0
    buf=torch.empty((BLOCK,slots.batch),dtype=torch.long,device=model.device)
    while todo or active:
        free=[j for j in range(slots.batch) if j not in active]
        if todo and (len(free)>=6 or len(free)>=len(todo)):
            while free and todo:
                add=free[:min(10,len(todo))]
                free=free[len(add):]
                for j in add:active[j]=(todo.pop(),[])
                slots.prefill(add,[ps[active[j][0]] for j in add])
        for k in range(BLOCK):
            buf[k].copy_(slots.token)
            slots.graph.replay()
        parts=buf.T.tolist()
        for j,(i,seq) in list(active.items()):
            tail=parts[j]
            seq.extend(tail)
            if len(seq)>=max(CAPS) or any(t in slots.eos for t in tail):
                seq,finished=truncate(seq,slots.eos)
                ready.append((i,seq,finished))
                del active[j]
        if len(ready)>=48 or (ready and not active and not todo):
            rows=score_fn(model,tok,ps,ready)
            with (OUT/(split+'.jsonl')).open('a') as f:
                for r in rows:print(json.dumps(r),file=f)
            generated+=sum(x['length'] for x in rows)
            ready=[]
            count+=len(rows)
            if first or count//256>mark or count==len(idx):
                elapsed=time.monotonic()-start
                print(split,count,len(idx),round(elapsed,1),'seconds',round(generated/elapsed),'output tok/s',
                      round(torch.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)
                first=False
                mark=count//256
    assert count==len(idx)

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--splits',nargs='+',default=list(SIZES),choices=list(SIZES))
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    assert valid()
    tok=AutoTokenizer.from_pretrained(ROOT,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to('cuda')
    slots=Slots(model)
    train,dev,test=load()
    data={'train':train[-6000:],'dev':dev,'test':test}
    probes=[prompt(tok,r['Problem'],r['options']) for r in test[:8]]
    slots.check(probes)
    slots.capture()
    # Ensure stale tokens in a refilled KV slot are masked, including after graph replay.
    slots.prefill(list(range(8)),probes)
    for _ in range(30):slots.graph.replay()
    slots.check(probes)
    for split in args.splits:run(split,data[split],model,tok,slots)
if __name__=='__main__':main()
