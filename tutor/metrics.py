"""Shared MathQA metrics, question templates and paired bootstrap intervals."""
from statistics import mean

import numpy as np

from tutor.agents import NUMBER, clean


def paired_ci(delta, ids, reps=5000):
    # 句式为抽样单位，保留同组题和每题两策略的配对。区间不衡量重训变异。
    sizes = np.bincount(ids)
    totals = np.bincount(ids, weights=delta)
    rng = np.random.default_rng(2026)
    boot = []
    for start in range(0, reps, 100):
        ix = rng.integers(len(sizes), size=(min(100,reps-start),len(sizes)))
        boot.extend(totals[ix].sum(1) / sizes[ix].sum(1))
    return np.percentile(np.array(boot) * 100, [2.5, 97.5])


def metrics(rec):
    n=len(rec)
    correct=sum(r['ok'] for r in rec)
    need=sum(r['need'] for r in rec)
    return dict(acc=100*correct/n, bad=sum(r['bad'] for r in rec),
                diagnosis=100*sum(r['diagnosed'] for r in rec)/need if need else 0,
                friendly=mean(r['friendly'] for r in rec),
                coverage=100*sum(bool(r['pred']) for r in rec)/n,
                missed_solve=sum('2' not in r['used'] for r in rec),
                retrieval_calls=mean(r['route'].count('定位')+r['route'].count('读题') for r in rec),
                utility=mean(r['ok']+.6*r['friendly']-.3*r['bad'] for r in rec))


def norm(q):
    return ' '.join(q['Problem'].lower().split())


def template(q):
    return NUMBER.sub('@',clean(norm(q)))
