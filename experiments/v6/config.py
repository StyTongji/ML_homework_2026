"""V6 output paths, token budgets and deterministic sample IDs."""
from pathlib import Path

import numpy as np


DOC = Path('docs/v6')
OUT = Path('results/v6')
CAPS = (512, 768, 1536)
SIZES = {'train': 2048, 'dev': 1024, 'test': 2985}


def selection(split):
    n={'train': 6000, 'dev': 4475, 'test': 2985}[split]
    return np.random.default_rng({'train': 621, 'dev': 622, 'test': 623}[split]).permutation(n)[:SIZES[split]].tolist()
