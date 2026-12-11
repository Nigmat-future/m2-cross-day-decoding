# 换一天，脑信号还能解码手指运动吗？

2026 年 12 月 11 日 · 选题调研与本地预实验。本文保留最初研究计划，后续实测与执行偏差见[最终报告](README.md)和[实验记录](PROTOCOL.md)。

**首选 BrainPilotBench 的 FALCON M2 派生任务。** 用同一只猕猴前几天的运动皮层信号训练。到新的一天，每 20 毫秒只读当前和过去的信号，预测两组手指的速度，第一组是食指，第二组包括中指、无名指和小指。最值得优化的是电极记录变化后，模型能否继续追踪短促、快速的动作。演示时把预测波形与同步记录的真实速度叠在一起，保留漏掉的峰值。[任务与原始数据说明](https://snel-repo.github.io/falcon/datasets.html) · [派生评测协议](https://github.com/NeuroAIHub/BrainPilotBench/blob/7f85fcd8d334cdc673d452ce12e519edc1e865fb/tasks/intracortical/falcon-m2-finger-velocity/protocol.json)

## 三个值得做的方向

1. **跨天手指速度解码，最适合模型对赛。** 96 个通道，两个连续输出。公开训练和验证文件共 13,234,392 字节，CPU 即可运行。逐帧输入限制清楚，能同时比较精度、延迟和代码可靠性。[任务卡](https://github.com/NeuroAIHub/BrainPilotBench/tree/7f85fcd8d334cdc673d452ce12e519edc1e865fb/tasks/intracortical/falcon-m2-finger-velocity)
2. **从斑胸草雀脑信号重建鸣唱频谱，最适合视听展示。** 先用训练集平均频谱做对照，再将神经输入与鸣唱配对打乱，检验模型是否只记住重复旋律。派生任务训练、验证、测试分别只有 40、8、9 个完整鸣唱片段。主指标是归一化频谱 MSE，若合成声音须标明合成方式。[B1 协议与样本数](https://github.com/NeuroAIHub/BrainPilotBench/blob/7f85fcd8d334cdc673d452ce12e519edc1e865fb/docs/invasive-task-preparation.md)
3. **从钙成像推断放电，最适合做算法研究。** 按实验室或记录数据集留出测试，对比 OASIS 与 CASCADE。在相同帧率、噪声和允许的未来帧数下测放电率相关性、事件 F1 和延迟。先核对时间对齐，CASCADE 维护者曾修复部分模型偏移一帧的问题。[GCaMP8 研究](https://www.nature.com/articles/s41592-026-03183-x) · [CASCADE 代码、修订记录和 Colab](https://github.com/HelmchenLabSoftware/Cascade)

## 首选方向已做小样本验证

[打开已执行的 Notebook](output/jupyter-notebook/m2-cross-day.ipynb) · [查看验证图](output/jupyter-notebook/m2-validation.png)。本地 Python 3.11 在 CPU 上运行。可用 [Colab 的上传笔记本功能](https://research.google.com/colaboratory/faq.html) 重跑，无需指定 GPU。尚未在云端执行。

使用 [DANDI 000953](https://dandiarchive.org/dandiset/000953) 的公开派生数据，原始贡献者为 Samuel R. Nason-Tomaszewski、Matthew J. Mender、Cynthia Chestek。固定版本并校验 30 个公开文件的 SHA-256。本次只使用 Train 和 Valid。2020 年 10 月 19、20、27 日共 6 段记录用于训练。正则强度按训练期两次向前验证的均值选择。10 月 28 日单独计分，共 17,782 帧。各方法使用相同的原始掩码、方差加权 R² 和候选正则强度。

| 岭回归输入 | 10 月 20 日开发回放 | 10 月 27 日开发回放 | 10 月 28 日公开验证 |
|---|---:|---:|---:|
| 仅当前帧 | 0.0176 | 0.0668 | 0.0720 |
| 240 ms 指数平滑 | −0.0060 | 0.0855 | 0.1106 |
| 400 ms 分段历史 | −0.0337 | 0.1587 | 0.1816 |
| 分段历史，减去局部均值 | 0.0295 | 0.2337 | 0.2132 |
| 指数平滑，局部标准化 | 0.0600 | 0.1729 | 0.1913 |
| **分段历史，局部标准化** | **0.0864** | **0.2408** | **0.2371** |

前两列用于选择参数，不能当作额外盲测。单独复现任务维护者的单段参考 R² 0.076008，用于检查评分正确性。

**有效改动。** 将最近 400 ms 分成五段，保留每段放电均值，按各通道最近 5 秒的原始计数去均值、缩放。与未标准化的同窗口模型相比，两者均选中 α = 10000，验证 R² 提高 0.0555，残差平方和减少约 6.8%。与仅去均值相比，R² 再高 0.0239。验证日等分六段，每段均优于相同窗口的未标准化模型。六段来自同一天，无法据此推断跨动物或跨月泛化。

![单日验证。左侧比较六种输入，右侧叠加实测与预测，底部按时间分段。](output/jupyter-notebook/m2-validation.png)

**目前的短板。** 大动作峰值明显偏低。下一项实验保持相同输入，用轻量因果时序卷积预测岭回归残差，与原模型对照。预先按训练集绝对速度的第 95 百分位定义各输出的高速帧，附报高速帧 MAE，主指标仍用全时段 R²。若只改善少数峰值却恶化主指标，保留线性模型。先验证跨天稳定性，再投入 Colab GPU。

**实时性边界。** 另写逐帧计算与批量预测比对，检查未来信息泄漏。三次本机 CPU 回放的单帧 P99 为 0.279、0.085、0.100 ms，三次各有 17,782 帧，均未达到 20 ms。计时包括缓冲、特征和回归，排除采集和传输。离线回放不证明闭环设备性能。

## 怎样比较 Astra 6.3 与 Claude

本轮只用于选题。没有调用 Claude，也没有用可核验的模型 ID 记录本轮会话。现有 [NeuroscienceBench](https://benchmarks.bio/neuroscience) 评估多类研究结论，无法替代这道算法题的同条件对照。

1. **同一起点。** 新建独立会话，保存双方实际模型 ID、日期、推理设置和工具版本。给双方相同的公开数据、评分函数、参考代码和任务描述。双方都拿到本次方案作为共同基线，或双方都不看本次结果。尽量保持工具环境一致，若比较 Codex 与 Claude Code 整套工具，就按工具组合署名。
2. **同等预算。** 建议各做 3 次独立尝试，每次 45 分钟，给相同硬件、工具、联网规则和运行上限。记录真实耗时、费用、人工干预和失败。训练只接触公开分区，验证结束后冻结全部代码和权重。禁止用测试标签、全日统计、未来帧或双向滤波。
3. **独立评分。** 优先走 [BrainPilotBench 维护者私有评测](https://github.com/NeuroAIHub/BrainPilotBench/blob/7f85fcd8d334cdc673d452ce12e519edc1e865fb/docs/private-evaluation.md)。四个留出日按日分别计算方差加权 R²，再等权平均。逐次公布每一天的分数、最差日、同机 P99 和失败次数，主比较取三次日均分的中位数。若拿不到私有评分，可在独立环境用公开原始记录重建留出集，明确标作自建评测。
4. **发布门槛。** 建议预先约定双方均有三次有效结果，胜方中位 R² 至少高 0.03，且按日中位数至少赢 3 天，CPU P99 低于 20 ms。否则公开实际差值和失败记录，不宣称明显领先。这是项目约定，不能代替统计显著性检验。

[FALCON 原始论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c2e6bb15be1894b8fb4e0f9bcad1739-Abstract-Datasets_and_Benchmarks_Track.html) 另有独立私有评测。[ABACUS](https://doi.org/10.1088/2634-4386/aec589) 在原版 M2 留出数据上报告 R² 0.35，使用无标签校准信号。[APST 预印本](https://arxiv.org/abs/2609.39080) 使用带标签的校准试次，报告 0.42。这两个数字只提供研究背景。这里的 0.2371 来自单日公开派生验证，三者不能直接排名。
