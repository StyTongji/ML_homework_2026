"""V3 representation caches and DQN variants."""
from pathlib import Path


CACHE = Path('data/v3')
OUT = Path('results/v3')
DOC = Path('docs/v3')
KINDS = {'dqn': (False, False), 'double': (True, False), 'dueling': (False, True), 'both': (True, True)}
ENVS = {'old': '12', 'new': 'v3'}
