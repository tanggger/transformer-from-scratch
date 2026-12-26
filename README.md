# Transformer from Scratch

A complete Encoder–Decoder Transformer implemented from first principles in
PyTorch — no `torch.nn.Transformer`, no `MultiheadAttention` — with padding /
causal masks, sinusoidal positional encoding, three-way weight tying, and a
terminal-based attention visualizer. Runs on Apple Silicon (MPS) or CPU.
Built as a study project to understand every data flow in
*Attention Is All You Need*.

---

# PyTorch 标准 Transformer（Mac MPS / CPU）

这是一个从底层手写的、完整的 Encoder-Decoder Transformer，实现依据论文
《Attention Is All You Need》。代码没有调用 `torch.nn.Transformer`、
`torch.nn.MultiheadAttention` 或融合版注意力 API，便于学习每一步的数据流，也减少
不同 PyTorch 版本在 MPS 后端上的算子兼容差异。

实现内容包括：

- 缩放点积注意力、Multi-Head Attention、padding mask 和 look-ahead 因果 mask；
- 正弦余弦位置编码，以及可学习位置编码开关；
- 完整 N 层 Encoder、Decoder 和 Encoder-Decoder 交叉注意力；
- 原论文的 Post-LayerNorm、残差、ReLU FFN 和可配置 dropout；
- 源/目标 token embedding 与输出 projection 三方权重共享；
- Xavier Uniform 权重初始化、忽略 padding 的交叉熵训练；
- MPS/CPU 自动选择、旁路执行链追踪、tqdm 训练仪表盘、top-3 推理表格和字符注意力热力图。

## 环境安装

建议使用 Python 3.10 或更高版本的独立虚拟环境。Apple Silicon Mac 需要 macOS
12.3 或更高版本，才能使用 PyTorch 的 `mps` 后端。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio
python -m pip install tqdm
```

本项目的运行时依赖只有 PyTorch 和 tqdm；没有 matplotlib、GUI 或其他可视化库。
安装后可检查 MPS：

```bash
python -c "import torch; print(torch.__version__); print(torch.backends.mps.is_available())"
```

输出 `True` 时程序自动选择 `mps`；否则自动回退到 `cpu`，不需要改模型代码。

## 运行

执行完整快速演示：

```bash
python transformer.py
```

程序依次执行：

1. 打印 `src`、`tgt`、padding mask、因果 mask 的 shape 和屏蔽位置数；
2. 通过只读 forward hooks 展示位置编码、每个 Encoder/Decoder 层和 projection 的执行链；
3. 在模拟复制任务上执行短训练，动态展示 loss、学习率、梯度范数和 token 吞吐；
4. 用 greedy decoding 自回归生成 token，展示停止原因、每步前缀、选择和 top-3；
5. 打印指定层、指定头的带刻度字符注意力热力图。

关闭额外终端可视化：

```bash
python transformer.py --no-terminal-visual
```

关闭后不会显示 tqdm、执行链、shape、指标面板、top-3 表格或热力图；不会注册
forward hooks、收集注意力矩阵、计算可视化统计或触发新增的 MPS 到 CPU 同步。模型
计算和必要校验保持不变。代码中对应的统一开关是
`enable_terminal_visual=True/False`。

选择热力图的注意力类型、层和头（层号、头号均从 0 开始）：

```bash
python transformer.py \
  --attention-kind decoder_cross \
  --attention-layer 1 \
  --attention-head 2
```

`--attention-kind` 可选：

- `encoder_self`：Encoder 自注意力；
- `decoder_self`：Decoder 掩码自注意力；
- `decoder_cross`：Decoder 对 Encoder 输出的交叉注意力。

若指定的层号或头号超出模型范围，程序会直接报告有效范围。

## 模型实例化

`Transformer` 类的默认模型尺寸对应论文 base 配置（6 层、512 隐藏维度、8 头、
2048 FFN）。`main()` 为了让 Mac 和 CPU 都能快速验证，使用了更小的演示配置：

```python
from transformer import Transformer, select_device

device = select_device()
model = Transformer(
    vocab_size=32000,
    d_model=512,
    n_heads=8,
    num_layers=6,
    d_ff=2048,
    dropout=0.1,
    max_seq_len=512,
    pad_idx=0,
    learnable_positional_encoding=False,
).to(device)
```

### 超参数说明

| 参数 | 含义 |
|---|---|
| `vocab_size` | 源端和目标端共用词表的大小 |
| `d_model` | token 表示和每层隐藏状态维度，必须能被 `n_heads` 整除 |
| `n_heads` | 每个多头注意力模块的注意力头数 |
| `num_layers` | Encoder 层数和 Decoder 层数，各自均堆叠该数量 |
| `d_ff` | 逐位置前馈网络的中间维度 |
| `dropout` | 位置编码、注意力概率、FFN 和残差分支统一 dropout 概率 |
| `max_seq_len` | 位置编码允许的最大输入/目标序列长度 |
| `pad_idx` | padding token id，也用于训练 loss 的 `ignore_index` |
| `learnable_positional_encoding` | `False` 使用论文正弦余弦编码；`True` 使用可学习位置嵌入 |

修改模型大小只需改变实例化参数。必须保持 `d_model % n_heads == 0`，并确保实际
序列长度不超过 `max_seq_len`。源、目标和输出层采用论文式权重共享，因此此实现使用
同一词表；若任务的源/目标词表不同，需要拆分两个 embedding 并取消三方共享。

## 前向传播与 mask

典型调用：

```python
import torch
from transformer import create_causal_mask

src = torch.tensor([[5, 8, 9, 0]])
tgt = torch.tensor([[1, 7, 6, 0]])
src_pad_mask = src.eq(0)                 # (batch, src_len)
tgt_pad_mask = tgt.eq(0)                 # (batch, tgt_len)
tgt_mask = create_causal_mask(tgt.size(1), src.device)  # (tgt_len, tgt_len)

logits = model(
    src.to(device),
    tgt.to(device),
    source_pad_mask=src_pad_mask.to(device),
    target_pad_mask=tgt_pad_mask.to(device),
    target_mask=tgt_mask.to(device),
)
print(logits.shape)  # (batch, tgt_len, vocab_size)
```

本实现中所有布尔 mask 都遵循同一约定：`True` 表示该注意力位置被屏蔽。

- **Padding mask**：阻止注意力读取补齐 token。源 padding mask 同时用于 Encoder
  自注意力和 Decoder-Encoder 交叉注意力；目标 padding mask 用于 Decoder 自注意力。
- **Look-ahead / causal mask**：上三角区域为 `True`，保证目标位置 `t` 只能看到
  `0..t`，不能偷看未来 token。没有显式传入时，模型会自动按目标长度创建。
- 两种目标 mask 会通过逻辑或合并，并广播到 `(batch, heads, query_len, key_len)`。

训练时应使用 teacher forcing：Decoder 输入为 `<BOS> + 目标序列`，监督标签为
`目标序列 + <EOS>`。示例使用：

```python
criterion = torch.nn.CrossEntropyLoss(ignore_index=pad_idx)
loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))
loss.backward()
```

这样 pad 位置不会参与 loss。`model.train()` 会启用全部 dropout；`model.eval()` 会
自动关闭 dropout。`greedy_decode()` 在推理前切换到 eval，并在结束后恢复原模式。

## 过程观测与终端可视化

所有新增能力位于独立的 `terminal_visual.py`，模型核心不导入它，也不需要修改
`forward()` 或返回值。`transformer.py` 只在 demo/训练/推理入口创建和调用观察器。

### 1. 前向执行链

`TerminalObserver` 使用 PyTorch `register_forward_hook()` 旁路采样以下边界：

```text
source/target/masks
  +-- Encoder
  |   +-- position
  |   +-- layer[0..N-1]
  +-- Decoder
  |   +-- position
  |   +-- layer[0..N-1]
  +-- Output projection
```

每个节点打印输入/输出 shape、dtype、device，以及最多 2048 个元素样本的 mean、std、
range 和 finite 比例。样本先截断、再复制到 CPU 后统计，避免给 MPS 图加入额外归约
算子。耗时是 host 侧流程参考；MPS 为异步执行，不能把该数值当严谨性能基准。

为避免无意义刷屏，默认只输出：

- 前向 demo 的一次完整执行链；
- 每个 epoch 第一个 batch 的训练 forward 链；
- 自回归推理的一次 Encoder 链和第一个 Decoder step 链。

### 2. 训练指标面板

`TrainingDashboard` 使用 tqdm 的动态单行进度，step 级字段包括：

| 字段 | 含义 |
|---|---|
| `loss` | 当前 step 的 padding-aware 交叉熵 |
| `lr` | 当前优化器学习率 |
| `grad` | 梯度裁剪前的全局梯度范数 |
| `tok_s` | 当前 step 有效非 padding token 吞吐，仅作进度参考 |

每轮结束打印 train loss、学习率、耗时、ETA 和 `▁▂▃▄▅▆▇█` loss sparkline；不会为
每个 step 新起一行。第一步额外打印一次
`batch -> zero_grad -> forward -> loss -> backward -> clip -> optimizer.step`，说明训练链。

### 3. 推理预测表

`print_inference_report()` 集中展示：源 token、生成 token、EOS/MAX_LENGTH 停止原因、
每一步 prefix 长度、最终选择、top-1 置信度条和 top-3 候选概率。所有步放在一张等宽
ASCII 表格中，便于对比置信度变化。

### 4. 注意力热力图

可单独导入：

```python
from terminal_visual import extract_attention_head, print_attention_heatmap
```

`extract_attention_head(...)` 负责选择注意力类型、层、头和 batch 样本；
`print_attention_heatmap(...)` 使用全矩阵统一概率刻度
`' ' · ░ ▒ ▓ █`，显示 query/key 索引、token 标签、矩阵 min/max，以及每个 query 的
峰值 key 和原始概率。全局刻度保留不同行之间的强弱关系，不会改变模型 attention。

默认最多显示前 32 个 query/key，超出会明确提示裁剪，避免长序列把终端刷满。终端
窗口仍建议调宽；如果窗口较窄，可调小函数的 `max_tokens` 参数。

## 开源实现参考

本次增量改进借鉴的是公开项目中已经稳定使用的工程边界，而不是复制 GUI 代码：

- [Harvard NLP Annotated Transformer](https://github.com/harvardnlp/annotated-transformer)：
  将 batch/epoch 训练状态、greedy decoding，以及 Encoder self、Decoder self、
  Decoder source attention 的抽取与展示分开；其 `run_epoch` 采用固定间隔训练日志，
  attention 展示先将矩阵映射到 token 行列。
- [karpathy/minGPT Trainer](https://github.com/karpathy/minGPT/blob/master/mingpt/trainer.py)：
  训练器通过 `on_batch_end` callback 暴露 loss、iteration、step 时间等状态，打印逻辑
  不进入模型实现。本项目用 `TerminalObserver`/`TrainingDashboard` 保持相同解耦边界。
- [tqdm](https://github.com/tqdm/tqdm)：使用动态进度和 postfix 聚合 step 指标，避免
  每一步独立 `print` 导致日志刷屏。
- [PyTorch Module hooks](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)：
  使用官方 forward hook 接口只读观察模块输入输出，不修改 Transformer 业务代码。

受“纯终端”约束，Harvard 示例中的 Altair 热力图没有引入；这里只保留其
`attention -> layer/head -> token 行列` 数据组织思路，输出改为字符矩阵。

## Mac MPS 注意事项

- MPS 只在 Apple Silicon、支持版本的 macOS 和 MPS 构建版 PyTorch 上可用；程序会
  安全回退到 CPU。
- 本实现使用基础的 `matmul`、`softmax`、`masked_fill`、线性层和 LayerNorm，没有
  依赖 CUDA、Flash Attention 或稀疏算子。
- MPS 为异步执行后端。若需要精确性能计时，应在计时边界调用
  `torch.mps.synchronize()`；当前 demo 的耗时/ETA 是训练进度提示，不是基准测试。
- 初次运行可能包含 MPS 图编译开销。小模型在 CPU 上有时反而更快；扩大模型或 batch
  后 MPS 优势通常才明显。
- 如果某个旧版 PyTorch 出现 MPS 算子错误，优先升级 PyTorch。调试时可临时设置
  `PYTORCH_ENABLE_MPS_FALLBACK=1`，但它可能让部分算子悄悄回退 CPU 并降低速度。

## 增量改进摘要

参考 Annotated Transformer 的训练/解码/三类 attention 职责拆分、minGPT 的训练事件
回调和 tqdm 动态指标模式，新增了只读 hook 执行链、分层节流日志、step/epoch 指标
面板、loss sparkline、生成候选置信度表，以及带全局刻度与峰值摘要的字符热力图。
Transformer 核心架构、mask、权重、嵌入、FFN 和 MPS 设备选择逻辑均未改动。
