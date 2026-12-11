# GPT‑6.3 Astra 与 Claude Opus 5.5 的跨天神经解码实验

**[第四轮 · 训练结束一年后的 20 天盲测](round4/README.md)** · Astra 第四版 R² 为 0.0663，Claude 第四版为 0.0507。Astra 赢 13 天，未达明显领先门槛。四个架构中，Claude 第二版主分最高（0.0799），Claude 第四版的峰值低估率最低（80.54%）。[逐日结果](round4/test.json) · [Colab 复现](https://colab.research.google.com/github/Nigmat-future/m2-cross-day-decoding/blob/main/round4/Colab.ipynb)

**[第三轮 · LINK 跨两年盲测](round3/README.md)** · 两方独立改版，在相同的 8 天记录上从头训练，冻结后再测 20 个新日期。Astra 第三版 R² 为 0.1328，Claude 第三版为 0.0699，Astra 赢 18 天。Claude 的高速 MAE 低 3.73%。与同数据重训的 Claude 第二版相比，Astra 第三版只高 0.0048。[公开权重和逐日结果](round3/) · [Colab 复现](https://colab.research.google.com/github/Nigmat-future/m2-cross-day-decoding/blob/main/LINK-Colab.ipynb)

**[第二轮配对复测](round2/README.md)** · 两边各自改进同一个参照架构并重复训练三个种子。Astra 新版四日中位 R² 为 0.3207，Claude 新版为 0.3246。赛外等权平均达到 0.3337。第二轮已知第一轮成绩，以下保留首轮留出结果。

## 第一轮 · M2 四日留出

**四天留出回放，Claude 的预测精度略高，Astra 的单帧延迟更低。** 两边各赢两个日期，均未达到事前约定的明显领先门槛。两套方案相对岭回归都把高速帧平均绝对误差降低约 23%。

![不同方案四日平均分和逐日走势](results/comparison.png)

## 为什么要换天测

只看公开验证日，Astra 三份方案的中位 R² 是 0.4850，高于 Claude 的 0.4701。换成四个未提供给参赛模型的后期记录日，排序反转。11 月 19 日差距尤其明显，Astra 当天只比岭回归高 0.0034。跨天漂移仍未解决。

| 方案 | 四日平均 R² | 高速 MAE | CPU 单帧 P99 | 10 月 30 日 | 11 月 18 日 | 11 月 19 日 | 11 月 24 日 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 岭回归 | 0.1694 | 0.03370 | 0.197 ms | 0.2129 | 0.2009 | 0.1532 | 0.1108 |
| GPT‑6.3 Astra | 0.3049 | 0.02600 | 1.116 ms | **0.4779** | 0.3212 | 0.1566 | **0.2470** |
| Claude Opus 5.5 | **0.3186** | 0.02600 | 1.809 ms | 0.4777 | **0.3613** | **0.2136** | 0.2229 |

每列分别取三份独立提交的中位数。主指标先对同一份提交的四日 R² 等权平均，再跨提交取中位数。右侧四列是按日期取中位数，不应直接对它们求平均来还原总分。六段记录共 15,403 个计分帧，1,572 个高速输出值。六份模型均没有耗时达到 20 ms 的回放帧。

Claude 主指标高 0.0137，低于事先约定的 0.03。Astra 的 P99 低 38.3%。CPU 延迟来自同机离线回放，不能直接解释为真人闭环反应速度。两边获得相同的模型设计时限、训练数据、样本顺序、参数上限和训练轮数，实际用时随架构而异。

| 提交 | 可训练参数 | 公开验证 R² | 四日平均 R² | 最差日 R² | 高速 MAE | P99，ms |
|---|---:|---:|---:|---:|---:|---:|
| [Astra 1](submissions/astra_1.py) | 41,044 | 0.4641 | 0.3049 | 0.1680 | 0.02592 | 1.194 |
| [Astra 2](submissions/astra_2.py) | 39,876 | 0.4989 | 0.3118 | 0.1566 | 0.02600 | 0.972 |
| [Astra 3](submissions/astra_3.py) | 27,540 | 0.4850 | 0.2864 | 0.1380 | 0.02624 | 1.116 |
| [Claude 1](submissions/claude_1.py) | 38,700 | 0.4551 | 0.3186 | 0.2112 | 0.02600 | 1.244 |
| [Claude 2](submissions/claude_2.py) | 55,204 | 0.4862 | 0.3357 | 0.2371 | 0.02584 | 1.809 |
| [Claude 3](submissions/claude_3.py) | 50,764 | 0.4701 | 0.3170 | 0.2136 | 0.02665 | 1.935 |

[完整逐日成绩和计分帧数](results/test.json) · [评分与异常记录](PROTOCOL.md)

## 算法改了什么

每 20 ms 接收 96 通道猕猴运动皮层放电计数，预测食指与中指、无名指、小指组的两路速度。每段记录独立重置模型，只有当前或更早的输入。

- **处理漂移。** 基线按最近 5 秒的各通道均值和方差进行标准化，再用最近 400 ms 分段均值做岭回归。六份模型都使用该预测和原始计数的标准化值。训练中随机丢弃电极通道，部分模型还扰动增益和偏移。
- **处理快速运动。** 模型读入最近 640 ms，学习何时放大线性预测、何时在静止期压低输出。训练损失对大速度样本增加权重。高速 MAE 以训练集各输出速度绝对值的第 95 百分位为界。它衡量高速帧误差，不等价于峰值时间或峰值幅度偏差。
- **模型差异。** Astra 三份方案都用短序列 GRU，第二份模型结合 240 ms 局部特征和速度变化。Claude 三份方案都混合了多个分支，第二份模型同时利用带和不带岭回归输入的循环网络与时间基函数模型。公开验证日，两边分别以第二份的 0.4989 和 0.4862 最高。正式比较保留全部六份。

[在 Colab 运行项目对照](https://colab.research.google.com/github/Nigmat-future/m2-cross-day-decoding/blob/main/M2-Colab.ipynb) · [查看初始调研与线性消融](PILOT.md)

独立的门控因果卷积网络共 43,796 个参数。在 Colab Tesla T4 上，10 月 28 日公开验证 R² 从 0.237106 提高至 0.470941，高速 MAE 从 0.031614 降到 0.020977。该项目对照不参与双模型比较，也不用于挑选六份提交。

## 复现

从仓库根目录运行。需要联网访问 GitHub、Hugging Face 和 DANDI。可先只用已发布的汇总数据生成图，或直接在 CPU 上用六份已训练权重重算留出分数。

```bash
python -m pip install numpy scipy scikit-learn matplotlib h5py requests threadpoolctl torch
python summary.py results
python evaluate.py results
```

若需从头训练，按下列顺序运行。默认输出目录为 `runs/`。建议使用 NVIDIA GPU。两种评测方式都会在指定目录写入 `test.json`，P99 会随硬件和负载变化。

```bash
python train.py
python evaluate.py runs
python summary.py runs
```

实测环境为 Python 3.11.14、PyTorch 2.2.2+cu121、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.8.0、h5py 3.15.1、requests 2.32.5、threadpoolctl 3.5.0 和 Matplotlib 3.10.8。六份正式训练在同一块 RTX 4060 Laptop 上串行完成，每份 12 轮，三对种子为 2401、2402、2403。CPU 单线程逐帧回放包括特征计算和模型推理，不包括传感器、采集卡和传输。

## 数据和证据

原始数据来自 Samuel R. Nason-Tomaszewski、Matthew J. Mender 和 Cynthia Chestek 的 [DANDI 000953](https://dandiarchive.org/dandiset/000953)，按 [BrainPilotBench M2](https://github.com/NeuroAIHub/BrainPilotBench/tree/7f85fcd8d334cdc673d452ce12e519edc1e865fb/tasks/intracortical/falcon-m2-finger-velocity) 划分。训练使用 2020 年 10 月 19、20、27 日，公开验证使用 10 月 28 日。留出日分数由本地计分器重建公开原始记录后计算。每段的输入、标签和掩码均与派生数据 SHA-256 一致。仓库不分发原始神经信号和测试标签。

[统一题面](challenge.txt) · [规则及失败记录](PROTOCOL.md) · [六份源码](submissions/) · [权重与逐日成绩](results/) · [评测前冻结记录](https://github.com/Nigmat-future/m2-cross-day-decoding/commit/adcb26f) · [日期筛选修复](https://github.com/Nigmat-future/m2-cross-day-decoding/commit/4bd5ad8)

局限包括一只动物、四个留出日、每方三次设计、不同 CLI 的系统提示和无法直接度量的服务端推理资源。公开源数据无法排除预训练接触。本地留出评测没有使用 [FALCON 官方私有测试](https://snel-repo.github.io/falcon/)，不能据此声称达到官方排名或推广到其他学科。
