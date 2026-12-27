"""Compare greedy next tokens after identical prefixes, including refilled KV slots."""
import torch
from decode_v6 import Slots
from infer_v6 import load,prompt,ROOT,AutoTokenizer,AutoModelForCausalLM,valid
from light_v6 import write,DOC

@torch.inference_mode()
def run():
    assert valid()
    tok=AutoTokenizer.from_pretrained(ROOT,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to('cuda')
    slots=Slots(model)
    slots.capture()
    dev=load()[1]
    table=[]
    for repeat in range(2):
        # Refill the same eight nonconsecutive slots with a second set of shorter inputs.
        src=dev[repeat*8:(repeat+1)*8]
        ps=[prompt(tok,r['Problem'],r['options']) for r in src]
        idx=[1,9,21,30,38,44,55,63]
        slots.prefill(idx,ps)
        previous=0
        for offset in (0,64,192,384):
            steps=[]
            for _ in range(previous,offset):
                steps.append(slots.token[idx].clone())
                slots.graph.replay()
            if steps:
                for p,tail in zip(ps,torch.stack(steps,1).tolist()):p.extend(tail)
            previous=offset
            for j,(slot,p) in enumerate(zip(idx,ps)):
                # Skip positions after a stop, as they would never be used by the experiment.
                if offset and any(t in slots.eos for t in p[-offset:]):continue
                reference=model(torch.tensor([p],device=model.device),use_cache=False,logits_to_keep=1).logits[0,-1].float()
                q=int(slots.token[slot].item())
                table.append(dict(refill=repeat,row=8*repeat+j,offset=offset,
                    same=int(q==reference.argmax().item()),gap=float((reference.max()-reference[q]).item())))
    write(DOC/'decode_check.csv',table)
    print('Teacher-forced probes',len(table),'matches',sum(r['same'] for r in table),'max logit gap',max(r['gap'] for r in table))
    assert sum(r['same'] for r in table) >= .90*len(table)
if __name__=='__main__':run()
