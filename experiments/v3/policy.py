"""Load a frozen V3 scheduler for later evaluations."""
import torch

from tutor.scheduler import model
from experiments.v3.config import KINDS, OUT


def net_for(env,kind,seed):
    net=model(dueling=KINDS[kind][1])
    net.load_state_dict(torch.load(OUT/f'{env}_{kind}_{seed}.pt',weights_only=True,map_location='cpu'))
    return net.eval()
