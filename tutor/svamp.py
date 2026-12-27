"""SVAMP data and numeric retrieval shared by the transfer experiments."""
import hashlib
import json
import urllib.request
from pathlib import Path

from tutor.agents import execute


URL = 'https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json'
SHA = '5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e'


def load_svamp(*, download=True):
    path = Path("data/SVAMP.json")
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("SVAMP version mismatch")
    data = json.loads(raw)
    if len(data) != 1000 or len({item["ID"] for item in data}) != len(data):
        raise ValueError("Invalid SVAMP IDs")
    return data


def numeric(nums,hits):
    """No options or reference equation. Return the first executable numeric result."""
    for _,formula,src in sorted(hits,key=lambda t:-t[0]):
        try: return execute(formula,nums)[0],src
        except (ArithmeticError,ValueError,IndexError,TypeError,KeyError): continue
    return None,-1
