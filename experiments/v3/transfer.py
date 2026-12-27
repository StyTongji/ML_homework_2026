"""No options, no equations at prediction time. Fixed 12-formula cap."""
import math
import torch

from tutor.agents import Reader, features
from tutor.prepare import raw
from tutor.records import write
from tutor.svamp import load_svamp, numeric
from experiments.v3.agents import candidates
from experiments.v3.config import DOC, OUT
from experiments.v3.demo import infer


def main():
    data=load_svamp()
    bank=raw()[0]
    reader=Reader(bank)
    qs=[r['Body']+' '+r['Question'] for r in data]
    fs,cs,p=infer(bank,qs,'cuda' if torch.cuda.is_available() else 'cpu')
    rows=[]
    for i,(q,lex) in enumerate(zip(qs,reader.lookup(qs,48),strict=True)):
        cand,_=candidates(bank,fs,cs,lex,{k:v[i] for k,v in p.items()})
        for name,hits in cand.items():
            v,idx=numeric(features(q)[0],hits)
            ok=v is not None and math.isclose(v,data[i]['Answer'],abs_tol=1e-6,rel_tol=1e-6)
            rows.append(dict(id=data[i]['ID'],name=name,pred=v,source=idx,ok=int(ok)))
    write(OUT/'svamp_rows.csv',rows)
    totals=[]
    for name in cand:
        group=[r for r in rows if r['name']==name]
        totals.append(dict(name=name,n=len(group),answered=sum(r['pred'] is not None for r in group),
                           correct=sum(r['ok'] for r in group)))
    write(DOC/'svamp.csv',totals)
    print(totals)
if __name__=='__main__':main()
