"""Fix the route to separate the effects of retrieval depth, deduplication and learned signals."""
import numpy as np

from tutor.agents import Locator, Reader, prepare
from tutor.metrics import metrics, paired_ci, template
from tutor.prepare import raw
from tutor.records import write
from tutor.scheduler import evaluate, rows
from experiments.v3.agents import candidates, unique
from experiments.v3.config import CACHE, DOC
from experiments.v3.neural import labels


def main():
    bank,tr,dev,test=raw()
    fs,cs=labels(bank)
    reader,locator=Reader(bank),Locator(bank)
    pred=dict(np.load(CACHE/'predictions.npz'))
    offset=len(tr)
    result=[]
    for part,src in [('dev',dev),('test',test)]:
        qs=[r['Problem'] for r in src]
        group={'base':rows(part+'12'),'dedup':[],'dense':[],'guided':[],'fusion':rows(part+'v3')}
        for i,(r,l,k) in enumerate(zip(src,reader.lookup(qs,48),locator.lookup(qs,48),strict=True)):
            orig=group['base'][i]
            c,_=candidates(bank,fs,cs,l,{v:p[offset+i] for v,p in pred.items()})
            for label,right in [('dedup',unique(k)),('dense',c['dense']),('guided',c['guided'])]:
                x=prepare(qs[i],r['options'],orig['attempt'],c['lex'],right)
                x.update(id=i,gold=r['correct'])
                group[label].append(x)
        offset+=len(src)
        ids=np.unique(list(map(template,src)),return_inverse=True)[1]
        for rule in [0,1]:
            prev=None
            for name,d in group.items():
                rec=evaluate(d,None,rule)
                ok=np.array([v['ok'] for v in rec])
                delta=ok-prev if prev is not None else ok*0
                lo,hi=paired_ci(delta,ids) if delta.any() else (0.,0.)
                result.append(dict(split=part,policy=['R','K'][rule],stage=name,correct=ok.sum(),
                                   delta_pp=100*delta.mean(),lo=lo,hi=hi,**metrics(rec)))
                prev=ok
    write(DOC/'isolation.csv',result)
if __name__=='__main__':main()
