"""A 的独立架构实验。只评估验证集的检索和解题，不训练或选择 DQN。"""
import csv
import json
from pathlib import Path

import numpy as np

from agents import Reader, Locator, Solver, features, options, NUMBER, clean
from prepare import load

OUT = Path("results")
# 同一份前 12 条排序的前缀供所有设置使用，候选上限为去重前条数。
ARMS = {"read6": (6, 0), "loc6": (0, 6), "read12": (12, 0),
        "loc12": (0, 12), "both": (6, 6)}
PAIRS = [("both", "read12"), ("both", "loc12"),
         ("read12", "read6"), ("loc12", "loc6")]


def save(name, records):
    with (OUT / ("architecture_" + name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def predict(bank, dev):
    questions = [row["Problem"] for row in dev]
    reader, locator = Reader(bank), Locator(bank)
    groups = {}
    records = []
    for i, (q, left, right) in enumerate(zip(questions, reader.lookup(questions, k=12),
                                            locator.lookup(questions, k=12), strict=True)):
        key = " ".join(NUMBER.sub("@", clean(q)).split())
        row = dict(id=i, template=groups.setdefault(key, len(groups)))
        nums, _, _ = features(q)
        choices = options(dev[i]["options"])
        for name, (a, b) in ARMS.items():
            hits = left[:a] + right[:b]
            ans = Solver.solve(nums, choices, hits)
            row[name] = ans["pred"]
            row[name + "_source"] = ans["source"]
            row[name + "_unique"] = len(set(f for _, f, _ in hits))
        row["gold"] = dev[i]["correct"]
        records.append(row)
    return records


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


def summarize(rows):
    n = len(rows)
    ids = [r["template"] for r in rows]
    flags, summary, pairs = {}, [], []
    for name, (a, b) in ARMS.items():
        correct = np.array([int(r[name] == r["gold"]) for r in rows])
        flags[name] = correct
        hits = int(correct.sum())
        answered = sum(bool(r[name]) for r in rows)
        entry = dict(arm=name, reader=a, locator=b, n=n, correct=hits,
                     wrong_choice=answered-hits, unanswered=n-answered,
                     accuracy_pct=100*hits/n, coverage_pct=100*answered/n,
                     unique_avg=sum(r[name+"_unique"] for r in rows)/n)
        summary.append(entry)
    for arm, ref in PAIRS:
        delta = flags[arm] - flags[ref]
        win, loss = int((delta > 0).sum()), int((delta < 0).sum())
        lo, hi = paired_ci(delta, ids)
        pairs.append(dict(arm=arm, reference=ref, win=win, loss=loss, tie=n-win-loss,
                          net=win-loss, delta_pp=100*delta.mean(), lo_pp=lo, hi_pp=hi,
                          templates=len(set(ids))))
    return summary, pairs


def check_prefixes(rows):
    """对照主实验中直接取前 6 条的缓存，检查同分时截断位置的影响。"""
    with Path("data/dev.jsonl").open(encoding="utf-8") as f:
        baseline = [json.loads(line) for line in f]
    assert len(baseline) == len(rows)
    assert all(b["id"] == r["id"] and b["gold"] == r["gold"] for b,r in zip(baseline,rows))
    checks = []
    for j,name in enumerate(("read6", "loc6", "both")):
        original = [b["answers"][j]["pred"] for b in baseline]
        checks.append(dict(arm=name,
                           changed=sum(p!=r[name] for p,r in zip(original,rows)),
                           direct6_correct=sum(p==r["gold"] for p,r in zip(original,rows)),
                           prefix6_correct=sum(r[name]==r["gold"] for r in rows)))
    return checks


def main():
    train, dev, _ = load()
    bank = train[:-6000]
    assert len(bank) == 23837 and len(dev) == 4475
    rows = predict(bank, dev)
    summary, pairs = summarize(rows)
    OUT.mkdir(exist_ok=True)
    if Path("data/dev.jsonl").exists():
        save("sensitivity", check_prefixes(rows))
    save("dev", rows)
    save("summary", summary)
    save("pairs", pairs)
    for entry in summary + pairs:
        print(entry)


if __name__ == "__main__":
    main()
