# C 部分基础能力增强与对照实验

面向课程必做要求（**分步解题、错题诊断、不泄答案中文讲解**，不含选做拓展），适配项目最新目录结构（`tutor/`、`experiments/`、`tests/`），在不修改 `tutor/agents.py`、`tutor/scheduler.py` 及既有 V1–V6 缓存与结果的前提下，新增独立模块与控制变量对照实验。

## 新增文件

| 文件 | 作用 |
| --- | --- |
| [experiments/part_c/solver.py](../../experiments/part_c/solver.py) | 增强选项解析（列表格式、冒号比例、带分数、面积/体积单位）、扩展白名单算子 `OPS_C`（补全 13 个 MathQA 常用基础算子）、全中文算子标签 `LABEL_C`（补全原缺失 9 个 + 新增 13 个）、增强单步诊断 `DoctorC`（支持千分位逗号、百分数、分数）及 `explain_c` |
| [experiments/part_c/evaluate.py](../../experiments/part_c/evaluate.py) | 固定 23,837 题检索库与 `Reader`/`Locator` top-6 候选，不重训 DQN，在 `dev`（4,475 题）与 `test`（2,985 题）上对照基础求解器与增强版求解器 |
| [tests/test_part_c.py](../../tests/test_part_c.py) | 7 组单元测试，覆盖新选项格式、除零与时间误判防护、全中文标签覆盖、白名单安全、案例 `#4` 修复与不泄答案、多格式诊断 |

## 复现命令

从仓库根目录运行：

```bash
python -m unittest -v
python -m experiments.part_c.evaluate
```

## 核心对照结果

### 1. 选项解析与标准公式可执行性（[option_audit.csv](option_audit.csv)）

| 划分 | 题数 | 基础版正确选项可解析 | 增强版正确选项可解析 | 净增 | 列表格式恢复 | 冒号比例恢复 | 带分数恢复 | 单位幂次恢复 | 标准公式可执行（原→新） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` | 4,475 | 4,102（91.66%） | 4,390（98.10%） | +288 | 104 | 147 | 11 | 26 | 4,387 → 4,439（+52） |
| `test` | 2,985 | 2,783（93.23%） | 2,931（98.19%） | +148 | 62 | 60 | 10 | 16 | 2,920 → 2,953（+33） |

### 2. 端到端检索解题与提示纯净度（[summary.csv](summary.csv)）

| 划分 | 通道 | 基础版答对（准确率） | 增强版答对（准确率） | 变化（pp） | 覆盖率（原→新） | 胜 / 负 | 中文提示英文算子残留（原→新） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` | `read6` | 2,324（51.93%） | 2,500（55.87%） | +3.93 | 57.39% → 61.61% | 176 / 0 | — |
| `dev` | `loc6` | 2,313（51.69%） | 2,490（55.64%） | +3.96 | 57.16% → 61.43% | 177 / 0 | — |
| `dev` | `both` | 2,350（52.51%） | 2,528（56.49%） | +3.98 | 58.61% → 62.95% | 178 / 0 | 25 → 0 |
| `dev` | `gold_formula` | 2,548（56.94%） | 2,775（62.01%） | +5.07 | 60.72% → 65.90% | 227 / 0 | — |
| `test` | `read6` | 1,549（51.89%） | 1,638（54.87%） | +2.98 | 57.22% → 60.50% | 89 / 0 | — |
| `test` | `loc6` | 1,535（51.42%） | 1,625（54.44%） | +3.02 | 56.82% → 60.23% | 90 / 0 | — |
| `test` | `both` | 1,569（52.56%） | 1,657（55.51%） | +2.95 | 58.46% → 61.88% | 89 / 1 | 15 → 0 |
| `test` | `gold_formula` | 1,694（56.75%） | 1,814（60.77%） | +4.02 | 60.30% → 64.42% | 120 / 0 | — |

说明：测试集 `both` 唯一退步样本为 `#1059`（`gold=d`，增强版因高相似新算子候选命中干扰项 `a`）。

### 3. 单步四则错题诊断多格式覆盖（[doctor_audit.csv](doctor_audit.csv)）

每类格式构造 100 条算术成立 + 100 条算术错误（结果偏移 `+1`）算式：

| 输入格式 | 基础版正确放行 / 错题检出 | 增强版正确放行 / 错题检出 |
| --- | ---: | ---: |
| 标准四则（`10 + 1 = 11`） | 100 / 100 | 100 / 100 |
| 千分位逗号（`1,000 + 50 = 1,050`） | 0 / 0 | 100 / 100 |
| 百分数（`20% * 30 = 6`） | 0 / 0 | 100 / 100 |
| 分数（`1/2 + 1/4 = 0.75`） | 0 / 0 | 100 / 100 |

### 4. 代表性修复测试案例（共 89 题，完整列表见 [repaired_cases.csv](repaired_cases.csv)）

- **`#4`**（冒号比例选项解析）：`the triplicate ratio of 1 : 9 is ?`，原未答 → 新选 `e`（`1 : 729`），步骤为 `1 ^ 3 ; 9 ^ 3 ; 1 ÷ 729`。
- **`#56`**（扩展算子 `square_edge_by_area`）：`find the length of the wire required to go 14 times round a square field containing 5625 m 2 .`，原未答 → 新选 `c`（`4200`）。
- **`#82`**（列表格式 + 冒号比例）：`in two triangles , the ratio of the areas is 4 : 3 and the ratio of their heights is 3 : 4 . find the ratio of their bases .`，原未答 → 新选 `c`（`16 : 9`）。
- **`#95`**（列表格式选项解析）：`34 . the side surface of a cylinder is rolled with a rectangular plate . if the perimeter of the circular base is 9 feet , and the diagonal of the rectangular plate was 15 ft . what is height of the of the cylinder ?`，原未答 → 新选 `a`（`12`）。
- **`#125`**（扩展算子 `log`）：`if n = 2 ^ 0.20 and n ^ b = 16 , b must equal`，原未答 → 新选 `c`（`20`）。

## 适用边界

- 本模块仅针对基础解题与单步算术诊断，不替代上游公式检索器或涉及复杂多步符号化简（如含 `√`、代数多项式、文字型 `none of these`）的题目。
- 与既有 `tutor/agents.py`、`tutor/scheduler.py` 及 V1–V6 权重/数据缓存完全解耦，不会引发下游重训需求。
