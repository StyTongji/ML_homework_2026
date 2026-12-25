"""Download pinned official Qwen files. Resume missing chunks and verify the complete weight."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,os,shutil,subprocess
from pathlib import Path

ROOT=Path("data/qwen-math")
REV="aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"
URL=f"https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct/resolve/{REV}/"
SHA="08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9"
SIZE=3087467144
PART=32*1024*1024
WEIGHT=ROOT/'model.safetensors'
def valid():
    if not WEIGHT.exists() or WEIGHT.stat().st_size!=SIZE:return False
    with WEIGHT.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==SHA

def fetch(start):
    end=min(start+PART,SIZE)
    path=ROOT/f'part-{start}'
    if path.exists() and path.stat().st_size==end-start:return
    subprocess.run(['curl','-fsSL','--max-time','180','--retry-all-errors','--retry','7','--range',f'{start}-{end-1}',URL+WEIGHT.name,'-o',str(path)],check=True)
    if path.stat().st_size!=end-start:raise ValueError(start)
    print('received',start//PART,flush=True)

def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    for name in ['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json']:
        if not (ROOT/name).exists():
            subprocess.run(['curl','-fsSL','--retry','3',URL+name,'-o',str(ROOT/name)],check=True)
    if valid():return
    parts=list(range(0,SIZE,PART))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch,parts[8:]+parts[:8]))
    tmp=ROOT/'model.tmp'
    with tmp.open('wb') as f:
        for start in parts:
            with (ROOT/f'part-{start}').open('rb') as src:shutil.copyfileobj(src,f)
    with tmp.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA: raise ValueError('Weight hash mismatch')
    os.replace(tmp,WEIGHT)
    for start in parts:(ROOT/f'part-{start}').unlink()
    print('Verified',SHA)
if __name__=='__main__':main()
