"""Shared seeds and the original 256-item MathQA pilot sample."""
import numpy as np


SEEDS=(13,42,87,101,202)


def sample():
    return np.random.default_rng(2026).choice(2985,256,replace=False).tolist()
