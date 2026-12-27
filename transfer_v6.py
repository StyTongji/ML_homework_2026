"""SVAMP external numeric sanity check. Store parsed numbers, never model text."""
import hashlib,json,math,re
from pathlib import Path
import torch
from probes import SHA
from infer_v6 import (Slots,fingerprint,OUT,ROOT,AutoTokenizer,AutoModelForCausalLM,
                      stream,read,valid)
from light_v6 import write,DOC
from eval_v3 import read as csv_read

def numeric(text):
    # Do not search calculations or choose the number closest to the reference.
    s=text.replace('−','-')
    answers=re.findall(r'\\boxed\{([^{}]+)\}',s)
    if not answers:
        answers=re.findall(r'(?im)^\s*(?:final )?answer\s*:\s*([^\n]+)',s)
    if not answers:return None
    term=answers[-1].strip(' \t$*').removesuffix('.')
    if not re.fullmatch(r'[+-]?(?:\d+(?:,\d{3})*)(?:\.\d+)?',term):return None
    number=float(term.replace(',',''))
    return number if math.isfinite(number) else None

def parse(model,tok,ps,done):
    return [dict(id=i,key=fingerprint(ps[i]),length=len(seq),eos=finished,
                 pred=numeric(tok.decode(seq,skip_special_tokens=True))) for i,seq,finished in done]

def question(tok,body,question):
    msgs=[dict(role='system',content='You are a helpful math assistant.'),
          dict(role='user',content=body+' '+question+
               r' Show brief calculations. End with the numerical result in \boxed{number}, using only a decimal or integer and no units inside the box.')]
    return tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)

@torch.inference_mode()
def main():
    raw=Path('data/SVAMP.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    data=json.loads(raw)
    assert len(data)==len({r['ID'] for r in data})==1000
    tok=AutoTokenizer.from_pretrained(ROOT,local_files_only=True)
    ps={i:question(tok,r['Body'],r['Question']) for i,r in enumerate(data)}
    if len(read('svamp',ps))!=len(ps):
        assert valid()
        model=AutoModelForCausalLM.from_pretrained(ROOT,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to('cuda')
        slots=Slots(model)
        slots.capture()
        stream('svamp',ps,model,tok,slots,parse)
    predictions=read('svamp',ps)
    assert set(predictions)==set(ps)
    old={r['id']:r for r in csv_read(Path('results/v3/svamp_rows.csv')) if r['name']=='neural'}
    table=[]
    # One annotation has 'Divison'. Only pool the spelling variants for reporting.
    groups=[r['Type'].replace('Common-Divison','Common-Division') for r in data]
    for group in ['all']+sorted(set(groups)):
        subset=[i for i,t in enumerate(groups) if group=='all' or t==group]
        for name in ['v3_neural','qwen_1536']:
            cnt=correct=0
            for i in subset:
                p=predictions[i]['pred'] if name=='qwen_1536' else old[data[i]['ID']]['pred']
                if p is None or p=='':continue
                cnt+=1
                correct+=int(math.isclose(float(p),data[i]['Answer'],rel_tol=1e-6,abs_tol=1e-6))
            table.append(dict(group=group,model=name,n=len(subset),parsed=cnt,correct=correct,acc=100*correct/len(subset)))
    write(DOC/'transfer.csv',table)
    print(table[:2])
if __name__=='__main__':main()
