# 学科教育答疑智能体 · MathQA 与 DQN 调度

机器学习课程题目 13。每道题有三次调用机会，调度器从读题理解、知识点定位、分步解题和错题诊断四个角色中选择下一步。学生端提供中文提示，把最后一步留给学生。

[实验报告](docs/实验报告.pdf) · [答辩幻灯片](docs/答辩.pdf) · [实验结果](docs/results/)

## 代码导航

从仓库根目录运行命令。第一次使用可先看[快速演示](#快速演示)。复现实验请按[各轮入口与旧脚本对照](experiments/README.md)选择版本。

| 位置 | 内容 |
|---|---|
| [tutor/](tutor/) | 数据准备、四个教学角色、DQN 调度与评估 |
| [tutor/qwen/](tutor/qwen/) | 权重下载、模型加载、提示词和 GPU 解码 |
| [experiments/](experiments/) | 按 v1 至 v6 存放各轮训练、评测、消融与绘图入口 |
| [tests/](tests/) | 单元测试和模块导入检查，运行 `python -m unittest -v` |
| [docs/](docs/) | 实验说明、结果表、图和汇报材料 |
| `data/`、`results/` | 本地数据和运行产物，仓库仅附带基础演示权重 |

## 第六轮 · MathQA 全量测试与按需调用 Qwen

[实验说明和复现步骤](docs/v6/README.md) · [方法对比图](docs/v6/comparison.png) · [结果汇总](docs/v6/summary.csv) · [配对置信区间](docs/v6/contrasts.csv) · [训练曲线](docs/v6/curves.png) · [成本消融](docs/v6/cost.png)

在全部 2,985 道 MathQA 测试题上，外层 DQN 调度教学角色，内层 DQN 决定是否调用 Qwen 和是否继续推理。下表汇总五个调度种子的平均结果。

| 策略 | 准确率 | Qwen 调用率 | 每题平均生成 token 数 |
|---|---:|---:|---:|
| 每题调用 Qwen | 81.41% | 100.00% | 451.0 |
| 原求解器留空时调用 | 80.97% | 32.82% | 163.6 |
| 可靠性阈值 0.75 | 84.72% | 44.40% | 216.9 |
| 验证集选出的双层 DQN | 84.51% | 45.59% | 218.6 |

相较每题调用 Qwen，双层 DQN 的准确率提高 3.10 个百分点，平均生成量降低 51.53%。相较可靠性阈值，准确率差为 −0.21 个百分点，95% 配对区间为 [−0.57, 0.16]，尚无证据表明 DQN 更准确。生成量由离线回放估算，未计入输入和重打分开销。

## 第五轮 · Qwen 长推理预算消融

[复现说明](docs/v5/README.md) · [结果汇总](docs/v5/summary.csv) · [配对置信区间](docs/v5/contrasts.csv) · [逐题记录](docs/v5/replay.csv)

在同一批 256 道 MathQA 抽样测试题上，Dueling DQN + Qwen 的准确率从 768 tokens 的 80.86%（207/256）升至 1,536 tokens 的 81.25%（208/256）。差值为 0.39 个百分点，95% 置信区间为 −0.79 至 +1.59 个百分点。固定规则搭配 Qwen 在各档的平均准确率均与 DQN 相同。

全部题目在 1,536 tokens 内生成结束，延长至 2,048 tokens 没有改变答案。第五轮统一批大小重新生成，比较推理长度时请使用本轮的 768 tokens 基线。上述结果仅适用于抽样测试。

## Qwen2.5-Math-1.5B-Instruct 与 DQN 调度消融

[第四轮复现说明](docs/v4/README.md) · [全量测试](docs/v4/test_summary.csv) · [选项偏好校正](docs/v4/choice_bias.csv) · [推理长度对照](docs/v4/budget.png) · [配对置信区间](docs/v4/budget_contrasts.csv)

保留四个 Agent 和三次调度预算，仅在原求解器未给出答案时调用 Qwen。MathQA 全部 2,985 题上，带动作约束的 Dueling DQN 原始准确率为 56.79%，192 token 回退为 62.71%，探索性校正直接打分的选项偏好后为 64.92%。

在固定随机抽取的 256 题上，回退生成上限从 192 提至 768 token 后，准确率从 66.41% 提至 79.69%。同一子集上固定规则搭配长推理也达到 79.69%。这一抽样结果不能代表全量测试成绩。

## 预训练编码器、神经求解器和 Double / Dueling DQN

[第三轮运行说明](docs/v3/README.md) · [实验对比图](docs/v3/comparison.png) · [组件消融](docs/v3/isolation.csv) · [调度对照](docs/v3/summary.csv)

## 扩展实验

[第二轮实验入口](docs/experiments/README.md) · [5 个种子的对照结果](docs/experiments/summary.csv) · [比较图](docs/experiments/tradeoffs.png)。本页原有结果对应首轮 3 个种子。

## 快速演示

以下为第一轮 CPU 演示。第六轮回放需要额外的缓存和权重，见[第六轮运行说明](docs/v6/README.md)。

建议在 Python 3.12 或 3.13 的虚拟环境中运行。只需 CPU，无需外部大模型服务。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
```

仓库带有演示权重 `results/main_13.pt`。第一次演示会下载 [MathQA 官方数据包](https://math-qa.github.io/math-QA/data/MathQA.zip) 并校验 SHA-256。离线运行时请提前将原始压缩包放在 `data/MathQA.zip`，无需解压。数据来源见 [MathQA 项目](https://math-qa.github.io/math-QA/) 和 [Amini 等，NAACL 2019](https://aclanthology.org/N19-1245/)。

替换题目时需同时提供英文题干、五个选项和一条可选的试算等式。无试算时传入 `--attempt ""`。

```bash
python demo.py --question "60 is what percent of 150 ?" --options "a ) 10 , b ) 20 , c ) 30 , d ) 40 , e ) 50" --attempt "60 / 150 = 0.6"
```

## 从头复现第一轮

从项目根目录按顺序执行。完整验证依赖训练生成的逐题记录和所有模型权重。

```bash
python -m tutor.prepare
python -m experiments.v1.train
python -m experiments.v1.analyze
python -m experiments.v1.check
python -m experiments.v1.architecture
```

| 文件 | 作用 |
|---|---|
| [tutor/prepare.py](tutor/prepare.py) | 校验原始数据，生成训练、验证、测试三个缓存 |
| [tutor/agents.py](tutor/agents.py) | 两路 TF-IDF 检索、公式执行、单步诊断和讲解 |
| [tutor/scheduler.py](tutor/scheduler.py) | 三步调度环境、奖励、DQN、经验回放及目标网络 |
| [experiments/v1/train.py](experiments/v1/train.py) | 训练 5 组配置 × 3 个随机种子，评估两条固定规则 |
| [experiments/v1/analyze.py](experiments/v1/analyze.py) | 生成曲线、配对胜负、分组和错题统计 |
| [experiments/v1/check.py](experiments/v1/check.py) | 重放保存的策略，核对逐题结果并汇总消融 |
| [experiments/v1/architecture.py](experiments/v1/architecture.py) | 独立比较五种检索候选分配方式 |
| [demo.py](demo.py) 和 [tests/test_core.py](tests/test_core.py) | 交互示例和单元测试 |

训练默认启动 4 个进程。内存有限时可在 Linux 上使用 `WORKERS=1 python -m experiments.v1.train`。绘图默认使用 Noto Sans CJK JP 字体，可在 `experiments/v1/analyze.py` 调整。每次运行将覆盖 `results/` 下同名文件，包括演示权重。提交修改时留意该权重是否需要更新。

## 第一轮参考结果

[报告对应的静态结果](docs/results/) 与重新运行生成的 `results/` 分开存放。下表中准确率分母为对应划分的全部题目，未答计错。

| 实验 | 评测数据 | 结果 |
|---|---|---|
| [固定规则与 DQN](docs/results/summary.csv) | 测试集 2,985 题 | 规则 R 为 52.33%，主配置 DQN 三次训练均值为 52.14% |
| [回放容量与目标网络更新间隔](docs/results/ablation.csv) | 测试集 2,985 题 | 主配置平均错配 7 次，更新间隔为 500 时平均错配 159.3 次 |
| [候选分配](docs/results/architecture_summary.csv) | 验证集 4,475 题 | 仅读题取 12 条为 53.32%，两路各取 6 条为 52.49% |

![DQN 的平均回报和损失曲线](docs/results/training.png)

检索库含 23,837 题，调度训练集含 6,000 题。诊断使用模拟试算，只校验单步四则运算。讲解结构分衡量内容完整性，不能代表真实学生学习效果。调试中曾根据测试集案例修复重复选项标记，结果按探索性课程实验解读。
