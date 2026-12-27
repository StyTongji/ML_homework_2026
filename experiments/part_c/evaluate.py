"""C 部分独立控制变量对照实验：tutor.agents vs experiments.part_c.solver。

固定原有 23,837 题检索库与 Reader/Locator top-6 候选，不重训 DQN，也不改写原缓存。
输出写入 docs/part_c/。
"""
import csv
import re
from pathlib import Path

from experiments.part_c.solver import (
    DoctorC,
    SolverC,
    execute_c,
    explain_c,
    parse_options,
    prepare_c,
)
from tutor.agents import (
    Doctor,
    Locator,
    OPS,
    Reader,
    Solver,
    execute,
    explain,
    features,
    options,
    prepare,
)
from tutor.prepare import load

OUT = Path('docs/part_c')
_UNTRANSLATED = re.compile(r'\b(?:' + '|'.join(sorted(re.escape(k) for k in OPS)) + r')\(')


def write_csv(name, records):
    OUT.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def classify_option_format(raw):
    text = raw.strip()
    if text.startswith('[') and text.endswith(']'):
        return 'list_format'
    if ':' in text:
        return 'colon_ratio'
    if re.search(r'\d+\s+\d+\s*/\s*\d+', text):
        return 'mixed_fraction'
    if re.search(r'\b(?:sq\.?\s*|cu\.?\s*)?(?:cm|mm|km|m|ft|in|yd)\s*\^?\s*[23]\b', text.lower()):
        return 'unit_power'
    return 'other'


def audit_split(split, rows, bank_reader, bank_locator):
    qs = [r['Problem'] for r in rows]
    lefts = list(bank_reader.lookup(qs, k=6))
    rights = list(bank_locator.lookup(qs, k=6))

    old_opt_ok = new_opt_ok = 0
    old_gold_exec = new_gold_exec = 0
    recovered_by_fmt = dict(list_format=0, colon_ratio=0, mixed_fraction=0, unit_power=0, other=0)

    old_preds = dict(read6=[], loc6=[], both=[], gold_formula=[])
    new_preds = dict(read6=[], loc6=[], both=[], gold_formula=[])
    old_eng_leaks = new_eng_leaks = 0
    repaired = []

    for i, (r, left, right) in enumerate(zip(rows, lefts, rights, strict=True)):
        q, raw_opts, gold = r['Problem'], r['options'], r['correct']
        nums, _, _ = features(q)
        o_old, o_new = options(raw_opts), parse_options(raw_opts)
        if gold in o_old:
            old_opt_ok += 1
        if gold in o_new:
            new_opt_ok += 1
        if gold not in o_old and gold in o_new:
            recovered_by_fmt[classify_option_format(raw_opts)] += 1

        gf = r['linear_formula']
        try:
            execute(gf, nums)
            old_gold_exec += 1
        except (ValueError, TypeError, ArithmeticError, KeyError, IndexError):
            pass
        try:
            execute_c(gf, nums)
            new_gold_exec += 1
        except (ValueError, TypeError, ArithmeticError, KeyError, IndexError):
            pass

        item_old = prepare(q, raw_opts, '', left, right)
        item_new = prepare_c(q, raw_opts, '', left, right)
        gold_hit = [(1.0, gf, 0)]
        g_old = Solver.solve(nums, o_old, gold_hit)
        g_new = SolverC.solve(nums, o_new, gold_hit)

        for idx, name in enumerate(('read6', 'loc6', 'both')):
            old_preds[name].append(item_old['answers'][idx]['pred'])
            new_preds[name].append(item_new['answers'][idx]['pred'])
        old_preds['gold_formula'].append(g_old['pred'])
        new_preds['gold_formula'].append(g_new['pred'])

        # 检查分步提示中是否残留未翻译的英文算子名
        h_old = explain(item_old, [0, 1, 2])
        h_new = explain_c(item_new, [0, 1, 2])
        if _UNTRANSLATED.search(h_old):
            old_eng_leaks += 1
        if _UNTRANSLATED.search(h_new):
            new_eng_leaks += 1

        if split == 'test':
            p_old = item_old['answers'][2]['pred']
            p_new = item_new['answers'][2]['pred']
            if p_old != gold and p_new == gold:
                fmt = classify_option_format(raw_opts)
                reason = 'option_parse' if (gold not in o_old and gold in o_new) else (
                    'extended_op' if g_new['pred'] == gold and g_old['pred'] != gold else 'both_or_other'
                )
                repaired.append(dict(
                    id=i,
                    format=fmt,
                    reason=reason,
                    problem=q,
                    options=raw_opts,
                    gold=gold,
                    old_pred=p_old,
                    new_pred=p_new,
                    new_steps=' ; '.join(item_new['answers'][2]['steps']),
                ))

    n = len(rows)
    opt_row = dict(
        split=split,
        n=n,
        old_gold_opt_ok=old_opt_ok,
        old_gold_opt_pct=round(100.0 * old_opt_ok / n, 2),
        new_gold_opt_ok=new_opt_ok,
        new_gold_opt_pct=round(100.0 * new_opt_ok / n, 2),
        gained=new_opt_ok - old_opt_ok,
        old_gold_formula_exec=old_gold_exec,
        new_gold_formula_exec=new_gold_exec,
        gained_formula_exec=new_gold_exec - old_gold_exec,
        **{f'rec_{k}': v for k, v in recovered_by_fmt.items()},
    )

    summary_rows = []
    golds = [r['correct'] for r in rows]
    for name in ('read6', 'loc6', 'both', 'gold_formula'):
        op_list, np_list = old_preds[name], new_preds[name]
        old_ok = sum(p == g for p, g in zip(op_list, golds))
        new_ok = sum(p == g for p, g in zip(np_list, golds))
        old_cov = sum(bool(p) for p in op_list)
        new_cov = sum(bool(p) for p in np_list)
        wins = sum(p2 == g and p1 != g for p1, p2, g in zip(op_list, np_list, golds))
        losses = sum(p1 == g and p2 != g for p1, p2, g in zip(op_list, np_list, golds))
        summary_rows.append(dict(
            split=split,
            arm=name,
            n=n,
            old_correct=old_ok,
            old_acc_pct=round(100.0 * old_ok / n, 2),
            new_correct=new_ok,
            new_acc_pct=round(100.0 * new_ok / n, 2),
            delta_pp=round(100.0 * (new_ok - old_ok) / n, 2),
            old_cov_pct=round(100.0 * old_cov / n, 2),
            new_cov_pct=round(100.0 * new_cov / n, 2),
            wins=wins,
            losses=losses,
            old_eng_leaks=old_eng_leaks if name == 'both' else '',
            new_eng_leaks=new_eng_leaks if name == 'both' else '',
        ))
    return opt_row, summary_rows, repaired


def audit_doctor():
    """在 4 类常见学生输入格式上各构建 100 条正确 + 100 条算错样本。"""
    cases = [
        (
            'standard',
            [f'{a} + {b} = {a + b}' for a in range(10, 20) for b in range(1, 11)],
            [f'{a} + {b} = {a + b + 1}' for a in range(10, 20) for b in range(1, 11)],
        ),
        (
            'comma_thousand',
            [f'{1000 + a * 100:,} + {b * 50} = {1000 + a * 100 + b * 50:,}' for a in range(10) for b in range(1, 11)],
            [f'{1000 + a * 100:,} + {b * 50} = {1000 + a * 100 + b * 50 + 1:,}' for a in range(10) for b in range(1, 11)],
        ),
        (
            'percent',
            [f'{p}% * {b} = {p * b / 100:g}' for p in range(10, 110, 10) for b in range(20, 120, 10)],
            [f'{p}% * {b} = {p * b / 100 + 1:g}' for p in range(10, 110, 10) for b in range(20, 120, 10)],
        ),
        (
            'fraction',
            [f'{a}/2 + {b}/4 = {(2 * a + b) / 4:g}' for a in range(1, 11) for b in range(1, 11)],
            [f'{a}/2 + {b}/4 = {(2 * a + b) / 4 + 1:g}' for a in range(1, 11) for b in range(1, 11)],
        ),
    ]
    rows = []
    for kind, valid, wrong in cases:
        old_ok = sum('成立' in Doctor.check(s) for s in valid)
        old_err = sum('有误' in Doctor.check(s) for s in wrong)
        new_ok = sum('成立' in DoctorC.check(s) for s in valid)
        new_err = sum('有误' in DoctorC.check(s) for s in wrong)
        rows.append(dict(
            format=kind,
            n_valid=len(valid),
            n_wrong=len(wrong),
            old_accept_ok=old_ok,
            old_catch_err=old_err,
            new_accept_ok=new_ok,
            new_catch_err=new_err,
        ))
    return rows


def main():
    train, dev, test = load()
    bank = train[:-6000]
    reader, locator = Reader(bank), Locator(bank)
    opt_rows, sum_rows, repaired_test = [], [], []
    for split, data in (('dev', dev), ('test', test)):
        opt_r, sum_r, rep = audit_split(split, data, reader, locator)
        opt_rows.append(opt_r)
        sum_rows.extend(sum_r)
        if split == 'test':
            repaired_test = rep
    doc_rows = audit_doctor()
    write_csv('option_audit.csv', opt_rows)
    write_csv('summary.csv', sum_rows)
    write_csv('doctor_audit.csv', doc_rows)
    write_csv('repaired_cases.csv', repaired_test)

    print('=== OPTION & GOLD FORMULA AUDIT ===')
    for r in opt_rows:
        print(r)
    print('=== SOLVER COMPARISON ===')
    for r in sum_rows:
        print(r)
    print('=== DOCTOR COMPARISON ===')
    for r in doc_rows:
        print(r)
    print(f'=== REPAIRED TEST CASES: {len(repaired_test)} ===')
    for r in repaired_test[:8]:
        print(f"#{r['id']} [{r['format']}/{r['reason']}] gold={r['gold']} old={r['old_pred']} new={r['new_pred']} | {r['problem'][:80]}")


if __name__ == '__main__':
    main()
