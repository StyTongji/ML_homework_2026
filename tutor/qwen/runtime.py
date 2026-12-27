"""Load local Qwen weights only when inference or tokenization is requested."""
import torch

from tutor.qwen.download import ROOT


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ROOT, local_files_only=True)


def load_model():
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        ROOT,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval().to("cuda")
