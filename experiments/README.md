# 实验代码索引

在仓库根目录执行 `python -m 包名.模块名`。例如，原来的 `python eval_v6.py` 现在是 `python -m experiments.v6.evaluate`。数据、权重和结果沿用原路径。旧版压缩包中的脚本仍按包内说明运行。

| 轮次 | 主要任务 | 代码 | 步骤与结果 |
|---|---|---|---|
| V1 | 四角色与基础 DQN | [v1](v1/) | [首轮复现](../README.md#从头复现第一轮) · [结果](../docs/results/) |
| V2 | 网络容量、检索深度、PPO 与消融 | [v2](v2/) | [运行说明](../docs/experiments/README.md) |
| V3 | 预训练编码器、神经求解器和 Double / Dueling | [v3](v3/) | [运行说明](../docs/v3/README.md) |
| V4 | Qwen 接入与短推理对照 | [v4](v4/) | [运行说明](../docs/v4/README.md) |
| V5 | 长推理预算配对实验 | [v5](v5/) | [运行说明](../docs/v5/README.md) |
| V6 | 全量测试与双层 DQN | [v6](v6/) | [运行说明](../docs/v6/README.md) |

## 从哪里开始

- **基础演示**可直接运行 `python demo.py`。若本地缺少 MathQA 数据，会在首次运行时下载。
- **准备 V3 的检索缓存**可依次运行 `python -m tutor.prepare` 和 `python -m experiments.v2.expand --cache-only`，跳过 V2 训练。
- **复算 V6 主表**需要已有的训练、验证、测试缓存、控制器权重和训练曲线。先执行 `python -m experiments.v6.evaluate`，再执行 `python -m experiments.v6.check`。首次生成缓存请参照[第六轮说明](../docs/v6/README.md)。
- **修改共享逻辑**时查看 [Agent 与公式执行](../tutor/agents.py)、[DQN 环境](../tutor/scheduler.py)、[路由和动作约束](../tutor/routing.py)、[评价指标](../tutor/metrics.py) 和 [Qwen 工具](../tutor/qwen/)。
- **新增实验**时可建立版本目录，训练、评测、检查和绘图入口分别命名为 `train.py`、`evaluate.py`、`check.py` 和 `plot.py`。公共模块不导入实验脚本。修改后从根目录运行 `python -m unittest -v`。

## 第六轮代码分工

| 方向 | 文件 |
|---|---|
| 数据与对照设置 | [config.py](v6/config.py) · [cache.py](v6/cache.py) · [episodes.py](v6/episodes.py) |
| 求解与诊断 | [light.py](v6/light.py) · [diagnosis.py](v6/diagnosis.py) · [demo.py](v6/demo.py) |
| Qwen 推理 | [infer.py](v6/infer.py) · [check_decode.py](v6/check_decode.py) · [transfer.py](v6/transfer.py) |
| 策略训练与分析 | [train.py](v6/train.py) · [evaluate.py](v6/evaluate.py) · [paths.py](v6/paths.py) |
| 结果复核与绘图 | [audit.py](v6/audit.py) · [check.py](v6/check.py) · [plot.py](v6/plot.py) |

## 旧脚本对照

下表列出原文件的主要位置。跨轮复用的函数已移入公共模块，各轮的配置和模型加载逻辑也有单独的文件。

| 原位置 | 当前位置 |
|---|---|
| `demo.py` | [demo.py](../demo.py) |
| `agents.py` | [tutor/agents.py](../tutor/agents.py) |
| `prepare.py` | [tutor/prepare.py](../tutor/prepare.py) |
| `scheduler.py` | [tutor/scheduler.py](../tutor/scheduler.py) |
| `fetch_math.py` | [tutor/qwen/download.py](../tutor/qwen/download.py) |
| `decode_v6.py` | [tutor/qwen/decode.py](../tutor/qwen/decode.py) |
| `test_project.py` | [tests/test_core.py](../tests/test_core.py) |
| `test_v2.py` | [tests/test_v2.py](../tests/test_v2.py) |
| `test_v3.py` | [tests/test_v3.py](../tests/test_v3.py) |
| `test_v4.py` | [tests/test_v4.py](../tests/test_v4.py) |
| `test_v6.py` | [tests/test_v6.py](../tests/test_v6.py) |
| `run.py` | [experiments/v1/train.py](v1/train.py) |
| `verify.py` | [experiments/v1/check.py](v1/check.py) |
| `architecture.py` | [experiments/v1/architecture.py](v1/architecture.py) |
| `analyze.py` | [experiments/v1/analyze.py](v1/analyze.py) |
| `scale.py` | [experiments/v2/scale.py](v2/scale.py) |
| `expand.py` | [experiments/v2/expand.py](v2/expand.py) |
| `routing.py` | [experiments/v2/routing.py](v2/routing.py) |
| `stabilize.py` | [experiments/v2/stabilize.py](v2/stabilize.py) |
| `compare_v2.py` | [experiments/v2/evaluate.py](v2/evaluate.py) |
| `probes.py` | [experiments/v2/probes.py](v2/probes.py) |
| `plot_v2.py` | [experiments/v2/plot.py](v2/plot.py) |
| `demo_v2.py` | [experiments/v2/demo.py](v2/demo.py) |
| `encode_v3.py` | [experiments/v3/encode.py](v3/encode.py) |
| `neural_v3.py` | [experiments/v3/neural.py](v3/neural.py) |
| `agents_v3.py` | [experiments/v3/agents.py](v3/agents.py) |
| `train_v3.py` | [experiments/v3/train.py](v3/train.py) |
| `eval_v3.py` | [experiments/v3/evaluate.py](v3/evaluate.py) |
| `isolate_v3.py` | [experiments/v3/isolate.py](v3/isolate.py) |
| `doctor_v3.py` | [experiments/v3/diagnosis.py](v3/diagnosis.py) |
| `transfer_v3.py` | [experiments/v3/transfer.py](v3/transfer.py) |
| `check_v3.py` | [experiments/v3/check.py](v3/check.py) |
| `plot_v3.py` | [experiments/v3/plot.py](v3/plot.py) |
| `infer_v3.py` | [experiments/v3/demo.py](v3/demo.py) |
| `qwen_v4.py` | [experiments/v4/infer.py](v4/infer.py) |
| `hybrid_v4.py` | [experiments/v4/train.py](v4/train.py) |
| `eval_v4.py` | [experiments/v4/evaluate.py](v4/evaluate.py) |
| `check_v4.py` | [experiments/v4/check.py](v4/check.py) |
| `bias_v4.py` | [experiments/v4/bias.py](v4/bias.py) |
| `budget_v4.py` | [experiments/v4/budget.py](v4/budget.py) |
| `budget_check_v4.py` | [experiments/v4/check_budget.py](v4/check_budget.py) |
| `plot_v4.py` | [experiments/v4/plot.py](v4/plot.py) |
| `long_v5.py` | [experiments/v5/infer.py](v5/infer.py) |
| `eval_long_v5.py` | [experiments/v5/evaluate.py](v5/evaluate.py) |
| `light_v6.py` | [experiments/v6/light.py](v6/light.py) |
| `diagnosis_v6.py` | [experiments/v6/diagnosis.py](v6/diagnosis.py) |
| `infer_v6.py` | [experiments/v6/infer.py](v6/infer.py) |
| `episodes_v6.py` | [experiments/v6/episodes.py](v6/episodes.py) |
| `train_v6.py` | [experiments/v6/train.py](v6/train.py) |
| `eval_v6.py` | [experiments/v6/evaluate.py](v6/evaluate.py) |
| `paths_v6.py` | [experiments/v6/paths.py](v6/paths.py) |
| `check_v6.py` | [experiments/v6/check.py](v6/check.py) |
| `plot_v6.py` | [experiments/v6/plot.py](v6/plot.py) |
| `check_decode_v6.py` | [experiments/v6/check_decode.py](v6/check_decode.py) |
| `transfer_v6.py` | [experiments/v6/transfer.py](v6/transfer.py) |
| `demo_v6.py` | [experiments/v6/demo.py](v6/demo.py) |
| `audit_v6.py` | [experiments/v6/audit.py](v6/audit.py) |
