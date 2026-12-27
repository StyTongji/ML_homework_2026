# 第三轮实验运行指南

[本轮代码](../../experiments/v3/) · [各轮入口](../../experiments/README.md)

本轮使用原 MathQA 划分，保留之前各轮的结果。新输出在 `results/v3/`，汇总在 `docs/v3/`。这一页记录如何运行和核对实验，不修改课程报告。

## 复现

从项目根目录运行。建议 Python 3.13，预训练权重和 MathQA 首次使用时需下载。此次运行使用本机缓存的 DistilRoBERTa、RTX 4060、PyTorch 2.7.1，编码器 GPU 半精度，求解器全精度，调度器 CPU 单线程多进程。CPU 可运行，浮点差异和同分截断可能使结果有小幅变化。

```bash
python -m pip install -r requirements-v3.txt
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 WORKERS=6
python -m unittest -v
python -m tutor.prepare
python -m experiments.v2.expand --cache-only
python -m experiments.v3.encode
python -m experiments.v3.neural
python -m experiments.v3.agents
python -m experiments.v3.train
python -m experiments.v3.evaluate
python -m experiments.v3.isolate
python -m experiments.v3.diagnosis
python -m experiments.v3.transfer
python -m experiments.v3.check
python -m experiments.v3.plot
python -m experiments.v3.demo --method dueling --seed 13
```

- 将本轮实验包中的缓存和结果放入当前仓库后，已有 3 份公式模型、40 份调度器和原始预测，可直接执行 `python -m experiments.v3.check`。检查脚本还需要本地 MathQA，缺少时自动下载。运行 `python -m experiments.v3.demo` 另需预训练模型。包内缓存仅供本地复核，请勿直接提交到 GitHub。
- 在线推理支持 `--method dqn`、`double`、`dueling`、`both`。默认用带动作约束的 Dueling，种子 13。加 `--raw` 可关闭约束。自定义输入需要同时传入英文 `--question`、五个字母标记的 `--options` 和一条 `--attempt`，无试算传空字符串。
- 本机已缓存模型时可使用 `HF_HUB_OFFLINE=1`。模型名 distilroberta-base，固定版本 fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b。也可设置 ENCODER_PATH 指向同版本本地目录。脚本只加载 safetensors 权重。
- 重跑会替换同名实验文件。更换公式模型或数据后请从相应阶段顺序重建，不要将旧调度器与新的候选缓存混用。

## 对照设置

1. 23,837 道训练库题构建索引、公式词表和分类标签。用数字位置占位符替换具体数字，编码器取非填充位置均值，最多 192 tokens。仅用训练库估计各维均值和方差。神经网络从 768 维向量映射到 512 维共享层，分别预测 7,030 种已见公式和 6 个 MathQA 题类。训练 18 轮，种子 13、42、87，三份 logits 平均后排序。神经求解器预测程序模板，由白名单执行器计算，不能自由生成新公式。
2. 读题通道保留结构 TF-IDF，定位通道使用预训练向量余弦相似度并加入 0.04 × 类别概率。每路先取 48 条，公式去重后最多留 12 条。再与前 12 个神经公式按倒数名次融合，各路保留 12 条。检索权重 1，神经权重 0.8，名次从 0 起，分母为名次加 2；高相似首条保留加分。旧版每路最多取 12 条再去重。新版检索和计算量更大。两路的相似度标度也有变化，旧调度器输入中的 6 类关键词特征保持不变。
3. 6,000 道独立题训练调度器。旧、新两套 Agent 各训练普通、Double、Dueling、Double + Dueling 四种 DQN，每种 5 个相同种子。隐藏层 64 × 2，普通头 5,444 参数，双分支头 5,509 参数。所有设置均为 12,000 题次、回放池 2,048、目标更新间隔 100 次优化、学习率 0.001。Double 由在线网络选动作、目标网络估值。Dueling 使用 V + A − mean(A)。所有模型取末轮。mask 前缀代表仅推理时限制到可完成三次合法调用且有解题的路径，无需重训。
4. 模拟试算不变。诊断反馈的新增检查只在输出阶段比对候选首步，不改奖励和调度结果。算术成立但同一对操作数的运算符或顺序与候选冲突时，提醒复核，不直接判错。结构分只表示提示完整程度。
5. 这是已有测试集上的探索性比较。5 个种子只重复调度训练，均使用同一组求解器集成。按数字归一化句式聚类抽样 5,000 次，计算配对差值的百分位区间，未包含重新训练求解器的不确定性，也未做多重比较校正。

## 结果文件

- [对照图](comparison.png)、[汇总](summary.csv)、[逐种子](seeds.csv)、[配对差值](contrasts.csv)、[按句式](slices.csv)、[事后上限](ceilings.csv)。acc 是全题准确率，bad 是错配次数，diagnosis 是有试算时诊断调用覆盖率，均非学生学习效果。utility 为原始不折扣总奖励。ruleR 有试算优先读题，ruleK 有试算优先定位；无试算都双路检索。
- [控制变量](isolation.csv) 在固定规则下比较原版、扩大检索并去重、语义检索、类别加权、神经融合。各行与前一行作差。增量与次序有关。
- [独立组件](agents.csv) 中 lex、dense、guided、neural、left、right 分别表示结构检索、语义检索、语义加类别、神经公式、融合读题、融合定位。top1 是与标注公式字符串相同的比例，correct 是匹配选项后的准确率，numeric 是有可解析正确选项的子集上第一个可执行结果的数值准确率，无选项参与求解。topic_ok 为六类数据标签准确率。[执行审计](audit.csv) 的 gold_formula_solves 只用于事后检查，受标注、数字抽取、公式执行和选项解析共同影响。
- [诊断](feedback.csv) 从测试集筛选标注程序能匹配正确选项、第一步为两个题内数值的四则运算、操作数和结果为正整数等条件的 692 题。各构造正常、替换运算符并重新算对、原结果加一三种试算。衡量与标注首步冲突的预警，不是自然学生错误识别率。
- [SVAMP 外部测试](svamp.csv) 使用原始 1,000 题，无选项，按排序取首个可执行值，数值容差 1e-6。用于检查求解器迁移，未评估 DQN。与第二轮候选深度不同。
- [调度参数及耗时](training.csv)、[求解器训练曲线数据](neural_fit.csv)。复核入口 `python3 -m experiments.v3.check` 重新加载三份求解器核对 512 条抽样预测，重放 40 个调度器在验证、测试两组上的有约束与无约束全部记录。
