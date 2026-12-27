"""Batched one-token Qwen2 inference on the local 4060. No model training.
Right-padded prefill through the reference HF model. Separate KV slots allow
refilling finished questions without recomputing still-active prompts.
"""
import torch

class Slots:
    def __init__(self,model,batch=64,capacity=1856):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        self.rotary = apply_rotary_pos_emb
        self.net=model
        self.batch=batch
        self.capacity=capacity
        device=model.device
        c=model.config
        assert (c.num_attention_heads,c.num_key_value_heads,c.hidden_size)==(12,2,1536)
        self.slot=torch.arange(batch,device=device)
        self.cq=torch.arange(batch+1,dtype=torch.int32,device=device)
        self.ck=self.cq*capacity
        self.kv=torch.zeros((c.num_hidden_layers,2,batch,capacity,2,128),device=device,dtype=model.dtype)
        self.pos=torch.zeros(batch,dtype=torch.long,device=device)
        self.token=torch.zeros_like(self.pos)
        self.eos=model.generation_config.eos_token_id
        self.graph=None

    def prefill(self,slots,prompts):
        n=len(prompts)
        m=max(map(len,prompts))
        s=torch.as_tensor(slots,device=self.pos.device)
        lengths=torch.tensor(list(map(len,prompts)),device=s.device)
        ids=torch.tensor([p+[0]*(m-len(p)) for p in prompts],device=s.device)
        # Causal attention means right padding cannot affect earlier positions.
        out=self.net.model(input_ids=ids,use_cache=True)
        z=out.last_hidden_state[torch.arange(n,device=s.device),lengths-1]
        self.token[s]=self.net.lm_head(z).argmax(-1)
        self.pos[s]=lengths
        for i,layer in enumerate(out.past_key_values.layers):
            self.kv[i,0,s,:m]=layer.keys.transpose(1,2)
            self.kv[i,1,s,:m]=layer.values.transpose(1,2)

    def forward(self):
        m=self.net.model
        x=m.embed_tokens(self.token[:,None])
        cos,sin=m.rotary_emb(x,self.pos[:,None])
        used=(self.pos+1).int()
        for layer,(keys,values) in zip(m.layers,self.kv.unbind()):
            a=layer.self_attn
            h=layer.input_layernorm(x)
            q=a.q_proj(h).view(self.batch,12,1,128)
            k=a.k_proj(h).view(self.batch,2,1,128)
            q,k=self.rotary(q,k,cos,sin)
            keys[self.slot,self.pos]=k.squeeze(2)
            values[self.slot,self.pos]=a.v_proj(h).view(self.batch,2,128)
            # Only the populated prefix of each slot participates in attention.
            z=torch.ops.aten._flash_attention_forward(
                q.squeeze(2),keys.flatten(0,1),values.flatten(0,1),
                self.cq,self.ck,1,self.capacity,0.,False,False,seqused_k=used)[0]
            x=x+a.o_proj(z.reshape(self.batch,1,-1))
            x=x+layer.mlp(layer.post_attention_layernorm(x))
        logits=self.net.lm_head(m.norm(x)[:,0])
        self.token.copy_(logits.argmax(-1))
        self.pos.add_(1).clamp_max_(self.capacity-1)
        return logits

    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.forward()

    def check(self,prompts):
        # Teacher-forced one-step comparison against the full Hugging Face model.
        n=len(prompts)
        self.prefill(list(range(n)),[p[:-1] for p in prompts])
        self.token[:n]=torch.tensor([p[-1] for p in prompts],device=self.pos.device)
        a=self.forward()[:n].float()
        b=torch.cat([self.net(torch.tensor([p],device=self.pos.device),
                              use_cache=False,logits_to_keep=1).logits[:,-1] for p in prompts]).float()
        cos=torch.nn.functional.cosine_similarity(a,b)
        top=(a.argmax(-1)==b.argmax(-1)).float().mean()
        print('Reference logits min cosine and argmax agreement',cos.min().item(),top.item(),flush=True)
        assert cos.min()>.999 and top>=.875
