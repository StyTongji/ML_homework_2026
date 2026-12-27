"""C 部分增强模块：补全选项解析、白名单公式执行、全中文分步讲解与单步错题诊断。

仅作用于 C 分工基础能力，独立于 tutor/agents.py，不影响既有 V1–V6 缓存、权重与测试。
"""
import ast
import math
import re

from tutor.agents import (
    CUES,
    LABEL,
    OPS,
    SYMBOL,
    TOPICS,
    clean,
    features,
    integer,
)


def _cube_root(v):
    if v < 0:
        raise ValueError
    return v ** (1.0 / 3.0)


def _heron(a, b, c):
    if a <= 0 or b <= 0 or c <= 0:
        raise ValueError
    s = (a + b + c) / 2.0
    rad = s * (s - a) * (s - b) * (s - c)
    if rad < 0:
        raise ValueError
    return math.sqrt(rad)


OPS_C = {
    **OPS,
    'log': lambda a: math.log(a),
    'surface_cube': lambda a: 6.0 * a * a,
    'cube_edge_by_volume': _cube_root,
    'square_edge_by_area': lambda a: math.sqrt(a),
    'volume_cone': lambda r, h: math.pi * r * r * h / 3.0,
    'volume_sphere': lambda r: (4.0 / 3.0) * math.pi * (r ** 3),
    'surface_cylinder': lambda r, h: 2.0 * math.pi * r * (r + h),
    'surface_rectangular_prism': lambda a, b, c: 2.0 * (a * b + b * c + a * c),
    'quadrilateral_area': lambda h, a, b: h * (a + b) / 2.0,
    'triangle_area_three_edges': _heron,
    'triangle_perimeter': lambda a, b, c: a + b + c,
    'rhombus_area': lambda a, b: a * b / 2.0,
    'permutation': lambda n, k: math.perm(integer(n), integer(k)),
}

LABEL_C = {
    **LABEL,
    # 补全原 OPS 中缺失中文名的 9 个算子
    'rectangle_perimeter': '求矩形周长',
    'triangle_area': '求三角形面积',
    'volume_cube': '求立方体体积',
    'square_perimeter': '求正方形周长',
    'volume_cylinder': '求圆柱体积',
    'volume_rectangular_prism': '求长方体体积',
    'max': '取较大值',
    'min': '取较小值',
    'negate_prob': '求对立概率',
    # 增补的 13 个 MathQA 常用基础算子
    'log': '取自然对数',
    'surface_cube': '求立方体表面积',
    'cube_edge_by_volume': '由体积求立方体棱长',
    'square_edge_by_area': '由面积求正方形边长',
    'volume_cone': '求圆锥体积',
    'volume_sphere': '求球体体积',
    'surface_cylinder': '求圆柱表面积',
    'surface_rectangular_prism': '求长方体表面积',
    'quadrilateral_area': '求梯形面积',
    'triangle_area_three_edges': '由三边求三角形面积',
    'triangle_perimeter': '求三角形周长',
    'rhombus_area': '求菱形面积',
    'permutation': '求排列数',
}

_UNIT_POW = re.compile(
    r'\b(?:sq\.?\s*|cu\.?\s*)?(?:cm|mm|km|m|ft|in|yd|meter|meters|metre|metres|inch|inches|feet|unit|units)\s*\^?\s*[23]\b'
)
_TIME_WORDS = re.compile(r'\b(?:a\.?m\.?|p\.?m\.?|hrs?|hours?|mins?|minutes?|secs?|seconds?)\b')


def _split_option_entries(raw):
    text = raw.strip()
    if text.startswith('[') and text.endswith(']'):
        try:
            items = ast.literal_eval(text)
            if isinstance(items, list) and len(items) == 5 and all(isinstance(x, str) for x in items):
                labeled = []
                for entry in items:
                    m = re.match(r'^\s*([a-e])\s*\)\s*(?:[a-e]\s*\)\s*)?(.+?)\s*$', clean(entry))
                    if not m:
                        return None
                    labeled.append((m[1], m[2]))
                return labeled
        except (SyntaxError, ValueError):
            pass
    cleaned = clean(text)
    labeled = re.findall(
        r'(?:^|,)\s*([a-e])\s*\)\s*(?:[a-e]\s*\)\s*)?(.+?)(?=,\s*[a-e]\s*\)|$)',
        cleaned,
    )
    return labeled


def _parse_single_option(part):
    p = re.sub(r'^([+-])\s+', r'\1', part.strip())
    p = _UNIT_POW.sub('', p).strip()
    # 1. 冒号比例（如 1 : 729），排除时间格式和零分母
    if ':' in p and not _TIME_WORDS.search(p):
        m = re.fullmatch(r'[^0-9+\-]*([+\-]?\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)[^0-9]*', p)
        if m:
            den = float(m[2])
            if den != 0.0:
                return float(m[1]) / den
            return None
    # 2. 带分数（如 5 1 / 2 或 -2 3 / 4）
    m = re.fullmatch(r'[^0-9+\-]*([+\-]?\d+)\s+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)[^0-9]*', p)
    if m:
        den = float(m[3])
        if den != 0.0:
            whole = float(m[1])
            frac = float(m[2]) / den
            return whole - frac if whole < 0 or m[1].startswith('-') else whole + frac
        return None
    # 3. 常规整数、小数、百分数或单分数
    m = re.fullmatch(r'[^0-9+\-]*([+\-]?\d+(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?[^0-9]*', p)
    if m and float(m[2] or 1):
        return float(m[1]) / float(m[2] or 1)
    return None


def parse_options(s):
    """解析 a–e 五个选项，兼容列表格式、重复标签、冒号比例、带分数与面积/体积单位。"""
    labeled = _split_option_entries(s)
    if not labeled or ''.join(k for k, _ in labeled) != 'abcde':
        return {}
    out = {}
    for letter, part in labeled:
        val = _parse_single_option(part)
        if val is not None and math.isfinite(val):
            out[letter] = val
    return out


def execute_c(formula, nums):
    """按扩展白名单 OPS_C 安全执行公式，并生成全中文步骤表达。"""
    values, steps = [], []

    def resolve(token):
        if re.fullmatch(r'n\d+', token):
            return nums[int(token[1:])]
        if re.fullmatch(r'#\d+', token):
            return values[int(token[1:])]
        if token == 'const_pi':
            return math.pi
        if token.startswith('const_'):
            return float(token[6:].replace('_', '.'))
        raise ValueError

    for term in formula.lower().strip('| ').split('|'):
        op, rest = term.strip().split('(')
        args = [resolve(x.strip()) for x in rest.rstrip(')').split(',')]
        val = float(OPS_C[op](*args))
        if not math.isfinite(val) or abs(val) > 1e12:
            raise ValueError
        values.append(val)
        if op in SYMBOL:
            expr = (' ' + SYMBOL[op] + ' ').join(f'{x:.12g}' for x in args)
        else:
            expr = LABEL_C[op] + '(' + ', '.join(f'{x:.12g}' for x in args) + ')'
        steps.append(expr)
    return values[-1], steps


class SolverC:
    @staticmethod
    def solve(nums, choices, candidates):
        seen = set()
        for score, formula, source in sorted(candidates, key=lambda x: -x[0]):
            if formula in seen:
                continue
            seen.add(formula)
            try:
                value, steps = execute_c(formula, nums)
            except (ValueError, TypeError, ArithmeticError, KeyError, IndexError):
                continue
            hits = [k for k, v in choices.items() if math.isclose(v, value, rel_tol=0.002, abs_tol=0.0001)]
            if len(hits) == 1:
                return dict(pred=hits[0], steps=steps, source=source, score=score)
        return dict(pred='', steps=[], source=-1, score=0.0)


_NUM_TOKEN = r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?'
_FRAC_OR_NUM = rf'(?:{_NUM_TOKEN}(?:\s*/\s*{_NUM_TOKEN})?)'
_BIN_NON_DIV = re.compile(rf'^\s*({_FRAC_OR_NUM})\s*([+*×÷−-])\s*({_FRAC_OR_NUM})\s*$')
_BIN_DIV = re.compile(rf'^\s*({_NUM_TOKEN})\s*/\s*({_NUM_TOKEN})\s*$')


def _parse_operand(text):
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', text.strip())
    if '/' in s:
        left, right = s.split('/', 1)
        a, b = _parse_operand(left), _parse_operand(right)
        if b == 0.0:
            raise ZeroDivisionError
        return a / b
    if s.endswith('%'):
        return float(s[:-1]) / 100.0
    return float(s)


class DoctorC:
    @staticmethod
    def check(attempt):
        """单步四则运算错题诊断，兼容千分位逗号、百分数与分数输入。"""
        if not attempt:
            return ''
        parts = attempt.split('=')
        if len(parts) != 2:
            return '请把有疑问的一步写成 a 运算符 b = c。'
        lhs, rhs = parts[0].strip(), parts[1].strip()
        m = _BIN_NON_DIV.fullmatch(lhs)
        if m:
            raw_a, sym, raw_b = m[1], m[2], m[3]
        else:
            m = _BIN_DIV.fullmatch(lhs)
            if not m:
                return '请把有疑问的一步写成 a 运算符 b = c。'
            raw_a, sym, raw_b = m[1], '/', m[2]
        if not re.fullmatch(_FRAC_OR_NUM, rhs):
            return '请把有疑问的一步写成 a 运算符 b = c。'
        op = {'+': 'add', '-': 'subtract', '−': 'subtract', '*': 'multiply', '×': 'multiply', '/': 'divide', '÷': 'divide'}[sym]
        try:
            a, b, c = _parse_operand(raw_a), _parse_operand(raw_b), _parse_operand(rhs)
            ok = math.isclose(OPS_C[op](a, b), c, rel_tol=1e-6, abs_tol=1e-8)
        except ZeroDivisionError:
            return '除数为零，请检查分母的含义。'
        except ValueError:
            return '请检查数字格式。'
        if ok:
            return '这一步算术成立。请再核对列式所用的数量关系。'
        return '这一步的' + dict(
            add='加法有误，检查进位。',
            subtract='减法有误，检查借位和相减顺序。',
            multiply='乘法有误，检查部分积和小数点。',
            divide='除法有误，试用商乘除数验算。',
        )[op]


def prepare_c(q, opts, attempt, left, right):
    nums, t, d = features(q)
    choices = parse_options(opts)
    return dict(
        topic=t,
        diff=d,
        attempt=attempt,
        nums=nums,
        sim=[lst[0][0] if lst else 0.0 for lst in (left, right)],
        answers=[SolverC.solve(nums, choices, c) for c in (left, right, left + right)],
        advice=DoctorC.check(attempt),
    )


def explain_c(item, route):
    """生成全中文分步教学提示，保留最后一步给学生，不输出标准答案与选项字母。"""
    lines = []
    for action in route:
        if action == 0:
            lines.append('读题｜按出现顺序整理数值：' + '、'.join(f'{x:.12g}' for x in item['nums']) + '。请给每个数标注单位和含义。')
        if action == 1:
            lines.append('定位｜' + TOPICS[item['topic']] + '。' + CUES[item['topic']])
        if action == 2:
            mask = int(0 in route) + 2 * int(1 in route)
            steps = item['answers'][mask - 1]['steps'] if mask > 0 else []
            if steps:
                lines.append('分步提示｜以下是相似题给出的候选思路，请先核对条件。')
                for j, step in enumerate(steps):
                    expr = ('先算 ' if j == 0 else '再算 ') + step
                    lines.append(f'  {j + 1}. ' + expr + ('，自己完成运算并核对单位。' if j == len(steps) - 1 else '，记下中间量。'))
            else:
                lines.append('分步提示｜没有找到可靠的选项匹配。先写出所求量与已知量的等式，再逐项代入。')
        if action == 3:
            lines.append('诊断｜' + item['advice'])
    return '\n'.join(lines)
