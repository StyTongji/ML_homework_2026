"""V4 prompt fingerprints, prediction cache and batch padding."""
import hashlib
import json

import torch

from tutor.qwen.download import REV
from experiments.v4.config import LIMIT, OUT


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
