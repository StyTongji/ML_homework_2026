"""Validate cached Qwen trajectories against prompt IDs and token budgets."""
import hashlib
import json

from tutor.qwen.download import REV
from experiments.v6.config import CAPS, OUT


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
