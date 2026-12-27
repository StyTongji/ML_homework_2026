"""Shared five-choice MathQA prompt for Qwen."""
import re


LETTERS='ABCDE'


def prompt(tok,problem,options):
    opts=re.sub(r'\b([a-e])\s*\)',lambda m:m[1].upper()+')',options)
    msgs=[dict(role='system',content='You are a helpful math assistant.'),
          dict(role='user',content=f'{problem}\n{opts}\nShow brief calculations, then finish with Answer: X where X is A, B, C, D or E.')]
    return tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
