"""Frozen text representations. Run from repo root with Python and transformers."""
import json,os,re
from pathlib import Path
import numpy as np
import torch
from prepare import load
from agents import NUMBER,clean
REV='fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b'
CACHE=Path('data/v3')
OUT=Path('results/v3')
DOC=Path('docs/v3')

def normalize(s):
    i=iter(range(1000))
    return NUMBER.sub(lambda m:f' number{next(i)} ',clean(s))

@torch.inference_mode()
def encode(texts,device):
    from transformers import AutoTokenizer,AutoModel
    modelname=os.getenv('ENCODER_PATH','distilroberta-base')
    tok=AutoTokenizer.from_pretrained(modelname,revision=REV)
    net=AutoModel.from_pretrained(modelname,revision=REV,use_safetensors=True).eval().to(device)
    if device=='cuda': net.half()
    idx=sorted(range(len(texts)),key=lambda j:len(texts[j]))
    result=np.empty((len(idx),768),np.float32)
    for start in range(0,len(idx),96):
        ids=idx[start:start+96]
        batch=tok([normalize(texts[i]) for i in ids],padding=True,truncation=True,max_length=192,return_tensors='pt').to(device)
        mask=batch.attention_mask.unsqueeze(-1).float()
        result[ids]=((net(**batch).last_hidden_state.float()*mask).sum(1)/mask.sum(1)).cpu().numpy()
        if start%4800==0: print('encoded',start+len(ids),flush=True)
    assert np.isfinite(result).all()
    return result

def raw():
    train,dev,test=load()
    return train[:-6000],train[-6000:],dev,test

if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    texts=[x['Problem'] for part in raw() for x in part]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device,len(texts),flush=True)
    np.save(CACHE/'features.npy',encode(texts,device))
