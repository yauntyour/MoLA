# MoLA：Mixture of Layer/Active

**MoLA** 是一个面向 Decoder-only Transformer 的全稀疏架构研究原型，把两类稀疏机制组合在同一个模型中：

- **MoA（Mixture of Active Experts）**：FFN 的 up 和 down 两个阶段都进行 token 级 top-k 稀疏激活；
- **MoL（Mixture of Layers）**：以序列为单位学习 decoder layer 的执行顺序，在 `R[N]` 块内对 N 个层做排列路由。

> 这里的“全稀疏”主要指 FFN 专家激活和层间路由路径。当前实现中，每个 `R` 块内的层仍然各执行一次，不会跳过层计算。

> **项目状态**：可训练的研究原型，不是生产推理框架。当前代码与早期设计稿有两处重要差异：
>
> 1. 层路由是**排列路由**：每个 `R` 块内每层恰好执行一次，不支持自环、重复访问或任意跳数；
> 2. “等效参数”是容量估算，不是实际参数量；实际参数与 active compute 由 [`param_calculator.py`](./param_calculator.py) 计算。

## 目录

- [特性](#特性)
- [目录结构](#目录结构)
- [架构](#架构)
- [参数与容量](#参数与容量)
- [快速开始](#快速开始)
- [数据格式与采样](#数据格式与采样)
- [SFT 数据工具](#sft-数据工具)
- [参数计算器](#参数计算器)
- [配置参考](#配置参考)
- [Checkpoint 与恢复](#checkpoint-与恢复)
- [日志与指标](#日志与指标)
- [注意事项与限制](#注意事项与限制)
- [相关文件](#相关文件)

## 特性

- **两阶段 MoA**：up/down 独立 top-k 路由，SwiGLU 专家，支持 `E²` 专家对组合容量。
- **序列级层排列**：`S + R[N] + ... + S` 布局，训练使用 Gumbel-Softmax straight-through 采样，推理使用确定性 argmax。
- **混合注意力**：anchor 层使用标准因果注意力，`R` 块内默认为分块线性注意力。
- **负载均衡**：MoA up/down balance loss + 基于历史频率的层平衡损失。
- **训练工程**：AdEMAMix + AdamW、bf16 autocast、梯度检查点、DDP、原子 checkpoint、`resume` / `init`。
- **推理入口**：`run.py` 单轮续写，`chat.py` 多轮对话；当前没有 KV cache。
- **配套工具**：参数/等效容量计算，SFT 数据编码与缓存。

## 目录结构

```text
MoLA/
├── model.py              # 核心模型：MoA、LayerRouter、注意力、MetaModel
├── train.py              # 预训练入口：数据、优化器、评估、checkpoint
├── run.py                # 单轮文本续写
├── chat.py               # 多轮对话（SFT checkpoint）
├── sft_data.py           # SFT 数据编码、标签构造与缓存读取
├── param_calculator.py   # 物理参数、active compute、等效容量计算
├── assets/
│   ├── MoA.svg           # MoA 概念示意图
│   └── FSRM.svg          # 层路由总体示意图
└── README.md
```

## 架构

### 整体布局

模型是 tied-embedding 的 Decoder-only Transformer：

```text
Token IDs
   │
   ▼
Tied Embedding
   │
   ▼
S0 ──► R[N0] ──► S1 ──► R[N1] ──► ... ──► R[N_{B-1}] ──► S_B
   │
   ▼
Hidden State
   │
   ▼
Tied LM Head ──► Logits
```

其中 `B = num_routed_blocks`，`N_i` 是第 `i` 个 routed block 的层数。

- `S` 是 **anchor layer**，按固定顺序执行；
- `R[N]` 是一个包含 N 个 decoder layer 的 **routed block**，块内层的执行顺序由 `LayerRouter` 学习；
- 默认 `n_layers = 4`、`num_routed_blocks = 1`，自动布局为：

```text
S0 ──► R[1, 2] ──► S3
```

- 如果 `num_routed_blocks = 2`、`n_layers = 9`，布局为：

```text
S0 ──► R[1, 2, 3] ──► S4 ──► R[5, 6, 7] ──► S8
```

自动放置 anchor 时，需要满足：

```text
anchor 数 = num_routed_blocks + 1
n_layers - anchor 数 必须能被 num_routed_blocks 整除
```

因此 `n_layers=8, num_routed_blocks=2` 会报错（剩余 5 层无法均分），而 `n_layers=9, num_routed_blocks=2` 可以。

![FSRM](./assets/FSRM.svg)

> 上图为总体概念示意。当前实现已改为每个 `R` 块内每层恰好执行一次（排列），默认使用序列均值摘要；图中的自环、重复访问和 “4 hops” 属于早期设计。

### 单个 Decoder Layer

每个 decoder layer 都包含三部分：

1. 因果注意力（anchor 层使用标准 softmax 注意力，routed 层默认为分块线性注意力）；
2. 两阶段 MoA；
3. 共享 SwiGLU FFN。

计算过程可以写成：

```text
H1 = X + Attention(RMSNorm(X))
H2 = H1 + MoA(RMSNorm(H1))
Δ  = (H1 - X) + (H2 - H1) + FFN(RMSNorm(H2))
X' = X + Δ
```

其中 `Δ` 是该层的分支输出。对于 routed block，外层路由器会对 `Δ` 乘以 straight-through 门控权重后再加回状态：

```text
X' = X + gate * Δ
```

anchor 层与 routed 层的整体结构一致（attention → MoA → shared FFN），区别是 anchor 层固定执行，且始终使用标准因果注意力。

注意力细节：

- 标准因果注意力对 q/k 应用 pairwise RoPE；
- 分块线性注意力使用 ELU+1 特征映射，chunk 大小由 `--linear_attention_chunk_size` 控制（默认 512）；当前线性注意力分支不使用 RoPE；
- RMSNorm 在 fp32 下计算统计量。

### MoA：两阶段稀疏 FFN

每个 MoA 专家是一个可拆分的 SwiGLU FFN：

```text
gate_up: D → 2H
down:    H → D
```

其中：

```text
H = d_model * moe_ratio
```

默认 `D = 256`、`moe_ratio = 4`，所以 `H = 1024`。

对每个 token：

```text
# Stage 1: up routing
u_logits = W_up · x + b_up
u_scores = softmax(u_logits)
(w_up, i_up) = normalize(topk(u_scores, k))
h = Σ_j w_up[j] · Up_{i_up[j]}(x)

# Stage 2: down routing
d_logits = W_down · h + b_down + u_logits
d_scores = softmax(d_logits)
(w_down, i_down) = normalize(topk(d_scores, k))
Δ = Σ_j w_down[j] · Down_{i_down[j]}(h)
```

关键点：

- up 和 down 的路由是**独立**的，两个阶段可以选中不同的专家；
- 选中的 top-k 权重会在 top-k 内部重新归一化；
- down 路由在 logits 上叠加了 up 路由的原始 logits 作为残差；
- 每个专家只存储一份 up/down 投影，但 up 与 down 的组合可以形成 `E²` 条“专家对”路径；
- 实际每个 token 只执行 up 阶段 top-k 个 up 投影，以及 down 阶段 top-k 个 down 投影。

![MoA](./assets/MoA.svg)

> 图中 `down_gate` 的初始化细节为早期示意；当前 `down_gate` 使用常规线性层初始化，并在 logits 上叠加 `up_logits` 残差。

MoA 的辅助损失为两个路由器的 balance loss 平均值：

```text
L_MoA = 0.5 · (L_up + L_down)
```

### LayerRouter：序列级层排列

`LayerRouter` 不是逐 token 路由，而是**逐序列**路由：同一个样本内的所有 token 共享同一个层执行顺序。初始 `current` 是虚拟层 ID `n_layers`，表示尚未进入任何层。

路由器读取：

- 当前序列的隐状态摘要：默认是 `mean(state, dim=1)`，可用 `--layer_router_input last` 改为最后一个 token；
- 当前层 ID；
- 当前是块内第几个位置；
- 当前块内仍未执行的层 mask。

打分过程：

```text
latent = summary + LayerEmb(current) + PositionEmb(position) [+ BlockEmb(block)]
logits = W_proj · latent + TransitionBias[current]
scores = softmax(logits / temperature)   # 只在 available layers 上
```

然后：

- 训练时：加入 Gumbel 噪声采样，使用 straight-through 门控；
- 评估时：直接 `argmax`，得到确定性排列；
- 每次选择一个层后，该层从 `available_mask` 中移除；
- 一个 `R` 块内的 N 个层各执行一次，形成 N 个层的一个排列。

在批次内，不同样本可能选择不同的层。实现会按目标层对 batch 行分组，只对选择了该层的样本执行该层，从而避免无效计算。

### 损失函数

总损失：

```text
L = CE + Σ_layer L_MoA(layer) + λ_layer · L_layer
```

- `CE`：下一个 token 的交叉熵；
- `L_MoA`：MoA up/down balance loss；
- `L_layer`：层路由的负载均衡损失，使用每个位置的层频率历史（EMA）与均匀分布的偏差；
- `λ_layer` 对应 `--layer_balance`，默认 `5e-2`；
- 当 `aux_mean=True`（默认）时，每层 MoA 的系数按 `moe_aux_coef / n_layers` 缩放。

MoA balance loss 的形式为：

```text
L_balance = n_options · Σ_o (count_o / N) · mean_tokens(scores[t, o]) · coef
```

其中 `N = token 数 × top_k`（`assignment` 的总槽位数）。

层平衡损失则按路由位置计算，并使用 `layer_history_decay` 控制历史频率的 EMA。

## 参数与容量

### 物理参数

`param_calculator.py` 使用以下公式（`D = d_model`、`H = moe_hidden`、`E = n_experts`、`V = vocab_size`、`N = n_layers`）：

| 组件 | 参数量 |
| --- | ---: |
| 注意力（QKV + out） | `4D²` |
| 每层 3 个 RMSNorm | `3D` |
| MoA 专家存储 | `E · 3DH` |
| 共享 FFN | `3DH` |
| MoA 路由器 | `(D + H)E + 2E` |
| 层间路由器 | 投影、层/位置/块 embedding、transition bias |
| Tied embedding / head | `V · D` |
| Head norm | `D` |

每层参数约为：

```text
layer_total = 4D² + 3D + 3EDH + 3DH + (D + H)E + 2E
```

总物理参数还要加上层间路由器、embedding 和 head norm。

### Active compute

当前每个 `R` 块内的层都会执行一次，因此每 token 的 decoder layer 执行次数等于 `n_layers`。active compute 主要包括：

- 每层一次注意力；
- 每层一次共享 FFN；
- up 阶段 top-k 个专家 up 投影；
- down 阶段 top-k 个专家 down 投影；
- MoA 和层间路由器的打分；
- 最后一次 tied output projection。

MoA 的路由开销来自 up/down 两个 token 级路由器；层路由开销来自每个块位置的序列级打分。`param_calculator.py` 的 active compute 估算会计入这些项。

### 等效容量

MoA 的 up/down 组合可以产生 `E²` 条专家对路径，例如 `E = 8` 时有 64 条组合路径；每个 token 实际 active 的 up/down 组合为 `k²` 条。

对于层路由，当前实现是排列：

- 一个包含 `N` 个层的 `R` 块有 `N!` 种执行顺序；
- `R_blocks` 个块独立排列时，路径数上界为 `(N!)^R_blocks`；
- `static_layers=True` 时路径数为 1。

> 重要：`E²` 和 `(N!)^R` 都是**容量/路径计数**，不是实际参数量的倍数。`param_calculator.py` 的 `conservative_equivalent` 会把每一层按 `E²` 个专家对估算总容量，但不会把参数量乘以层路径数。

早期设计允许层重复访问，因此曾使用 `L^R` 作为路径上界；当前排列实现使用 `(N!)^R`。

### 默认配置的示例结果

```bash
python param_calculator.py \
  --vocab-size 6400 \
  --d-model 256 \
  --n-heads 4 \
  --n-layers 4 \
  --n-experts 8 \
  --top-k 2 \
  --moe-ratio 4 \
  --verify-model
```

输出摘要：

```text
Physical parameters
  total                 31,045,720
  tied embedding/head    1,638,400
  MoA expert storage    25,165,824
  shared FFN             3,145,728

Conservative equivalent capacity
  MoA expert pairs      64 per layer
  equivalent total      207,206,488
  equivalent / physical 6.674x
  MoL path upper bound  2
```

其中 `31,045,720` 是实际物理参数；`207,206,488` 是采用 `E²` 专家对约定得到的保守等效容量，不应理解为真实显存占用或可免费获得的参数。

`--verify-model` 会实例化 `MetaModel` 并检查公式结果与 `model.num_parameters()` 一致。

## 快速开始

### 环境

- Python 3.9+（开发环境使用 3.12）
- PyTorch 2.x（使用 `scaled_dot_product_attention`、autocast、可选 `torch.compile`）
- NumPy
- `tokenizers`（仅 `run.py`、`chat.py`、`sft_data.py` 需要）

```bash
pip install torch numpy tokenizers
```

仓库没有提供 `requirements.txt`；请按自己的 CUDA 版本选择 PyTorch 安装方式。GPU 训练推荐 CUDA，CPU 也可运行但速度较慢；bf16 autocast 只在 CUDA 上启用。

### 数据

训练数据是已经 tokenize 的 int32 二进制流，通过 JSON manifest 描述：

```text
datasets/cache/
├── train.bin
├── val.bin
└── your_meta.json
```

`your_meta.json` 示例：

```json
{
  "vocab_size": 6400,
  "bins": {
    "train": "train.bin",
    "val": "val.bin"
  },
  "bytes_per_token": {
    "train": 3.2,
    "val": 3.2
  },
  "splits": {
    "train": { "tokens": 1000000000 },
    "val": { "tokens": 5000000 }
  },
  "tokenizer": "tokenizer/Minimind"
}
```

字段说明：

- `vocab_size`：必需，必须与 tokenizer 和 checkpoint 一致；
- `bins.train` / `bins.val`：必需，int32 token 流；相对路径会先相对 manifest 所在目录解析，再相对仓库根目录解析；也支持绝对路径；
- `bytes_per_token`：可选，标量或 `{train, val}`；用于计算 BPB，也可用 `--bytes_per_token` 覆盖；
- `splits.*.tokens`：可选，仅用于校验文件 token 数并打印警告；
- `tokenizer`：可选，`run.py` 会从训练 checkpoint 记录的 manifest 中读取它来寻找 tokenizer。

manifest 也支持 preset 包装：

```json
{
  "presets": {
    "my_dataset": {
      "vocab_size": 6400,
      "bins": { "train": "train.bin", "val": "val.bin" }
    }
  }
}
```

`train.py` 默认的 `--meta` 是 `datasets/cache/mix_bil3b_minimind_meta.json`，该文件不在仓库中，需要自行准备数据。

### 训练

```bash
python train.py \
  --meta datasets/cache/your_meta.json \
  --out checkpoints/Meta-V9 \
  --steps 5000
```

不传 `--steps`（或传 `--steps 0`）时训练一个 epoch。默认按随机窗口采样：

```bash
python train.py --meta datasets/cache/your_meta.json
```

如果希望“一个 epoch 覆盖每个不重叠窗口一次”，使用：

```bash
python train.py --meta datasets/cache/your_meta.json --epoch_sampler
```

单步 token 数为：

```text
batch × grad_accum × seq_len × world_size
```

常用训练示例：

```bash
# 从已有 checkpoint 加载同名同形状张量，重新开始优化器和学习率调度
python train.py --meta datasets/cache/your_meta.json \
  --out checkpoints/Meta-V10 \
  --init checkpoints/Meta-V9.pt

# 精确续训：恢复权重、优化器、step、LR scheduler、采样器和 RNG
python train.py --meta datasets/cache/your_meta.json \
  --out checkpoints/Meta-V9 \
  --resume auto
```

`--init`（别名 `--base`）与 `--resume` 的区别：

- `--init`：只加载名称和形状匹配的张量，忽略缺失/不匹配项；优化器、step 和 LR schedule 从头开始；模型结构以命令行参数为准；
- `--resume`：完整恢复一次训练，采用 checkpoint 中保存的模型配置，并要求 LR schedule、world size 等与当前运行一致。

当 base checkpoint 的 MoA 专家数与当前模型不同时，MoA 路由器会复制重叠的专家行；其余缺失张量保持随机初始化。

多 GPU 训练使用 `torchrun`：

```bash
torchrun --nproc_per_node=4 train.py \
  --meta datasets/cache/your_meta.json \
  --out checkpoints/Meta-V9 \
  --device cuda
```

多 GPU 续训时必须保持相同的 GPU 数量；否则请用 `--init` 开始新的训练。

常用运行时选项：

- `--grad_checkpoint`：反向传播时重算每层，节省显存；
- `--compile`：实验性 `torch.compile`，失败时会回退；
- `--dtype bf16|fp32|auto`：默认在支持 bf16 的 CUDA 上启用 autocast；
- `--lr_schedule onecycle`：需要配合 `--warmup 0`；OneCycleLR 续训不能使用 `--reset_optimizer`；
- `--eval_every 100`：每 100 步评估；设为 0 则只在最后评估；
- `--eval_batches 20`：验证窗口数量；
- `--stop_at N`：调试用，完成第 N 步后停止；
- 创建 `<out>.STOP` 文件可让训练在下一个 step 安全停止并保存 `_interrupt.pt`。

优化器分组：

- 矩阵参数使用 `AdEMAMix`（`--ademamix_*` 控制 alpha、beta2、beta3 和 warmup）；
- embedding、norm、bias 和 `layer_router` 使用 `AdamW`；
- `--router_lr_scale` 默认 `0.01`，用于降低层间路由器的学习率；
- `--router_freeze_steps N` 可在前 N 步冻结层间路由器。

### 推理：单轮续写

```bash
python run.py \
  --ckpt checkpoints/Meta-V9_best.pt \
  --prompt "人工智能是"
```

常用选项：

```bash
# 贪心解码
python run.py --ckpt checkpoints/Meta-V9_best.pt \
  --prompt "def fib(n):" --temperature 0 --max_new_tokens 64

# 限制上下文
python run.py --ckpt checkpoints/Meta-V9_best.pt \
  --prompt "..." --max_context 2048 --max_new_tokens 128
```

行为说明：

- `run.py` 会优先从 checkpoint 的训练 manifest 中读取 `tokenizer`；也可以用 `--tokenizer <目录>` 显式指定（目录中需有 `tokenizer.json`）；
- 如果 manifest 没有 tokenizer，则根据词表大小猜测：`vocab_size <= 8192` 使用 `tokenizer/Minimind`，`vocab_size >= 200000` 使用 `tokenizer/Qwen`；
- 若 tokenizer 中存在 `<|im_start|>`，prompt 默认会在开头加入它，可用 `--no_bos` 关闭；
- 默认在 `<|im_end|>` 和 `<|endoftext|>` 停止，可用 `--stop` 覆盖；
- 支持 `--temperature`、`--top_k`、`--top_p`、`--repetition_penalty`；
- 模型当前**没有 KV cache**：每生成一个 token 都会对当前窗口做一次完整 forward。请控制 `--max_new_tokens` 或降低 `--max_context`；
- 如果 prompt 超过可用上下文，会从左侧截断并打印警告。

> `run.py` 的自动 checkpoint 查找顺序是 `checkpoints/Meta-V7.pt`、`checkpoints/Meta-V7_best.pt`、`checkpoints/archive/Meta-V7.pt`、`checkpoints/archive/Meta-V7_best.pt`，而 `train.py` 默认输出前缀是 `checkpoints/Meta-V9`。训练后请显式传入 `--ckpt checkpoints/Meta-V9_best.pt`，或自行修改 `run.py` 顶部的默认路径。

### 推理：多轮对话

`chat.py` 面向 SFT checkpoint，使用 `<|im_start|>` / `<|im_end|>` 对话格式：

```bash
python chat.py \
  --model checkpoints/Meta-V9_best.pt \
  --tokenizer tokenizer/yi64k/tokenizer.json
```

也可以直接问一句：

```bash
python chat.py \
  --model checkpoints/Meta-V9_best.pt \
  --tokenizer tokenizer/yi64k/tokenizer.json \
  --prompt "你好"
```

交互命令：

```text
/help              显示帮助
/exit  /quit       退出
/clear /reset      清空上下文
/system            查看当前 system prompt
/system <文本>     修改 system prompt 并清空上下文
/history           查看当前上下文
```

`chat.py` 的默认路径是：

```text
archives/v9_sft_mix_v2_79k/v9_sft_mix_v2_best.pt
tokenizer/yi64k/tokenizer.json
```

这些文件不在仓库中，需要按实际路径传参。`chat.py` 还硬编码了特殊 token ID：

```text
<|im_start|> = 6
<|im_end|>   = 7
<|endoftext|> = 2
```

tokenizer 不匹配时会在加载阶段直接报错。`chat.py` 使用严格 state_dict 加载（`strict=True`），checkpoint 必须与当前 `model.py` 完全兼容。

## 数据格式与采样

### Token 流

`TokenStream` 用 `np.memmap` 读取 int32 token 流。每个训练样本是一个长度为 `seq_len` 的连续窗口：

```text
input  = tokens[start : start + seq_len]
target = tokens[start + 1 : start + seq_len + 1]
```

因此每个 bin 至少需要 `seq_len + 2` 个 token。

### 采样器

- `WindowSampler`（默认）：在 `[0, max_offset]` 内均匀随机采样窗口，允许重复；
- `EpochWindowSampler`（`--epoch_sampler`）：枚举所有不重叠窗口，每个 epoch 打乱后各访问一次；这更接近“完整 epoch”；
- 验证集：在验证流上取固定数量的、均匀间隔的窗口，整个训练过程中保持不变。

## SFT 数据工具

`sft_data.py` 提供 SFT 数据的 tokenization、label 构造和缓存读取，但仓库中**没有包含 SFT 训练入口**；可以把它接到自己的训练循环中。

输入是 JSONL，每行一个对话：

```json
{"messages": [{"role": "system", "content": "你是一个助手。"}, {"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]}
```

编码规则：

- `messages` 必须是非空列表；
- `role` 只能是 `system`、`user`、`assistant`；
- `system` 消息必须位于第一条；
- 每条消息编码为 `[<|im_start|>] + tokenize("role\ncontent") + [<|im_end|>]`；
- 只有 `assistant` 消息的 token 参与 loss，其余位置 label 为 `-100`；
- 对话末尾追加 `<|endoftext|>`，仅当最后一条是 assistant 时参与 loss；
- 必须至少包含一个 assistant token。

主要函数：

| 函数 | 作用 |
| --- | --- |
| `load_tokenizer(path)` | 加载 tokenizer 并校验特殊 token ID |
| `encode_chat(tok, record)` | 将一条对话编码为 `(tokens, labels)` |
| `load_examples(path, tok, shuffle_seed)` | 读取 JSONL 并返回样本列表与统计信息 |
| `pack_examples(examples)` | 将多条对话拼接成连续的 `ids` / `labels` |
| `load_cache(path)` | 读取 `.npz` 缓存（`ids`、`labels`、`chats`、`max_chat_tokens`、`vocab_size`） |

## 参数计算器

```bash
python param_calculator.py --help
```

常用示例：

```bash
# 人类可读输出
python param_calculator.py \
  --vocab-size 6400 --d-model 256 --n-heads 4 --n-layers 4 \
  --n-experts 8 --top-k 2 --moe-ratio 4

# 机器可读输出
python param_calculator.py --json > model_stats.json

# 校验物理参数公式
python param_calculator.py --verify-model
```

其他选项：

- `--num-routed-blocks`：`R` 块数量；
- `--anchor-layers` / `--anchor-after-hops`：手工指定 anchor；
- `--no-auto-anchor`：关闭自动 anchor 放置；
- `--static`：计算静态顺序执行（无层路由）的基线；
- `--weight-bytes 2|4`：按 2 字节或 4 字节估算权重显存，不含优化器状态和激活。

注意：`param_calculator.py` 的命令行默认值与 `ModelConfig` / `train.py` 的默认值不同（例如它默认 `vocab-size=64000`、`d-model=512`、`n-layers=10`）。要复现训练配置时请显式传入相同参数。

## 配置参考

### 模型默认值

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `vocab_size` | 6400 | 由数据 manifest 覆盖 |
| `d_model` | 256 | 隐藏维度 |
| `n_heads` | 4 | `head_dim = 64` |
| `n_layers` | 4 | 总层数，包含 anchor |
| `n_experts` | 8 | MoA 专家数 `E` |
| `top_k` | 2 | up/down 各自 top-k |
| `moe_ratio` | 4 | `H = 4D = 1024` |
| `max_seq_len` | 4096 | 训练时默认等于 `--seq_len` |
| `moe_aux_coef` | `1e-2` | `aux_mean=True` 时按层均分（CLI: `--moe_aux`） |
| `num_routed_blocks` | 1 | anchor 数 = `R + 1`（CLI: `--num_routed_blocks`） |
| `layer_router_input` | `mean` | `mean` 或 `last`（CLI: `--layer_router_input`） |
| `layer_gumbel` | `true` | 仅训练时使用（CLI: `--no_layer_gumbel` 关闭） |
| `linear_routed_attention` | `true` | `R` 块内使用线性注意力（CLI: `--no_linear_routed_attention` 关闭） |
| `layer_balance_coef` | `5e-2` | 层路由平衡系数（CLI: `--layer_balance`） |
| `layer_history_decay` | `0.9` | 层频率历史 EMA（CLI: `--layer_history_decay`） |
| `final_norm` | `false` | 输出前 RMSNorm（CLI: `--final_norm`） |
| `logit_softcap` | `0.0` | 0 表示关闭（CLI: `--logit_softcap`） |

`final_norm=true` 时，logits 计算前会应用 `head_norm`；`logit_softcap>0` 时，logits 会经过 `cap * tanh(logits / cap)`。

### 常用训练参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--meta` | `datasets/cache/mix_bil3b_minimind_meta.json` | 数据 manifest |
| `--seq_len` | 4096 | 训练窗口长度 |
| `--batch` | 4 | micro-batch |
| `--grad_accum` | 2 | 梯度累积步数 |
| `--steps` | 0 | 0 表示一个 epoch |
| `--lr` | `1e-4` | 最大学习率 |
| `--min_lr` | `1e-5` | 余弦衰减终点 |
| `--warmup` | 100 | 线性 warmup 步数 |
| `--lr_schedule` | `cosine` | `cosine` 或 `onecycle` |
| `--wd` | 0.01 | 矩阵参数权重衰减 |
| `--clip` | 0.5 | 梯度裁剪 |
| `--out` | `checkpoints/Meta-V9` | checkpoint 前缀 |
| `--resume` | `none` | `auto` 或 checkpoint 路径 |
| `--init` / `--base` | `none` | 加载匹配张量并重新开始训练 |
| `--device` | `auto` | 自动选择 CUDA/CPU |
| `--dtype` | `auto` | `auto` / `bf16` / `fp32` |
| `--grad_checkpoint` | `false` | 梯度检查点 |
| `--epoch_sampler` | `false` | 每个不重叠窗口访问一次 |
| `--eval_every` | 100 | 0 表示只在最后评估 |
| `--eval_batches` | 20 | 验证窗口数量 |
| `--log_every` | 10 | 0 表示关闭日志 |

完整参数请运行：

```bash
python train.py --help
```

### 特殊配置说明

- `layer_hops`：早期路由设计的遗留字段，当前排列路由不使用它来决定执行层数；默认是 `2 * n_layers`。
- `anchor_after_hops`：目前主要参与配置校验和保存，不改变当前前向中 “anchor → R 块 → 下一个 anchor” 的执行顺序。
- `--anchor_layers` / `--no_auto_anchor_layers`：手动指定 anchor，或关闭自动放置；手动指定时应保证 anchor 数与 R 块布局一致。
- `static_layers`：在 `ModelConfig` 中可用，表示按 `layer 0..N-1` 顺序执行、不做层路由；`train.py` 没有直接暴露这个开关，`param_calculator.py --static` 可计算该基线。

## Checkpoint 与恢复

训练会写出以下文件：

```text
<out>.pt                    # 最后一次保存
<out>_best.pt               # 最佳验证 loss（CE + aux）
<out>_interrupt.pt          # Ctrl+C / STOP 文件触发的中断保存
<out>_numerical_failure.pt  # 数值异常时的诊断保存
```

`--out` 是文件名前缀而不是目录；重复使用同一个前缀会覆盖对应的 checkpoint 文件。写入方式为 `torch.save` 到临时文件后 `os.replace`，因此单个文件不会出现半写状态。checkpoint 包含：

- 模型配置；
- 模型权重；
- 优化器状态；
- step、best validation loss；
- LR scheduler 状态；
- 数据采样器状态；
- NumPy / PyTorch / CUDA RNG 状态；
- 训练参数 `args`；
- 分布式 world size。

`--resume auto` 会选择 `<out>.pt` 和 `<out>_interrupt.pt` 中修改时间较新的一个。切换优化器类型时，续训可以加 `--reset_optimizer` 重建优化器状态（OneCycleLR 续训除外）。旧版使用 `sinkhorn_iters` 或 `mixer.*` 的 checkpoint 会被明确拒绝；如果需要从旧权重开始，请使用 `--init <旧 checkpoint>` 并配合当前架构参数。

## 日志与指标

训练日志示例（数值仅作格式示意）：

```text
step   100/5000 | lr 9.80e-05 | loss 4.1203 ce 3.9810 aux 0.1393 bpb 1.2345 | gnorm 0.82 | 12.3k tok/s | 4096 MiB
route ent=0.812 unique=1.00 dead=0.00 dom=0.31 maxp=0.54 self=0.00 repeat=0.00 reuse=0.000 maxvis=1.0 posimb=0.082 hmass=1.000 diversity=1.00 freq=[0.48,0.52]
```

主要路由指标：

| 指标 | 含义 |
| --- | --- |
| `route_entropy` | 路由分布的归一化熵；越高越分散 |
| `route_unique_fraction` | 至少被选中一次的路由层比例 |
| `route_dead_fraction` | 从未被选中的路由层比例 |
| `route_dominance` | 最热层被选中的比例 |
| `route_mean_max_prob` | 路由器平均最大概率 |
| `route_path_diversity` | batch 内不同排列数 / batch size |
| `route_position_imbalance` | 各位置历史层频率与均匀分布的偏差 |
| `route_history_mass` | 路由历史缓冲区的平均总质量 |
| `route_layer_freq` | 各路由层的总选择频率 |
| `route_position_layer_freq` | 每个块位置上的层频率矩阵 |

当前实现没有自环，因此以下指标是兼容性占位值，不应作为训练信号解读：

```text
route_self_rate      = 0
route_repeat_rate    = 0
route_reuse_penalty  = 0
route_max_visits     = 1
```

如果 manifest 提供了 `bytes_per_token`，日志和评估还会输出 BPB：

```text
bpb = CE / ln(2) / bytes_per_token
```

## 注意事项与限制

- **不是“跳层”模型**：当前每个 `R` 块内的层都会执行一次，层路由只决定顺序；每个样本仍然执行全部 `n_layers` 个 decoder layer。
- **没有 KV cache**：`run.py` 和 `chat.py` 每生成一个 token 都会重新计算整个上下文，长文本生成较慢。
- **默认路径不完整**：数据、tokenizer、checkpoint 和 `archives/` 都不在仓库中；请按实际路径传参。
- **`run.py` 默认查找 Meta-V7**，而 `train.py` 默认输出 Meta-V9；训练后请显式使用 `--ckpt checkpoints/Meta-V9_best.pt`。
- **`chat.py` 的 tokenizer 约束**：硬编码 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>` 的 ID 为 6/7/2，只适用于匹配的 tokenizer。
- **旧 checkpoint 不兼容**：包含 `sinkhorn_iters` 或 `mixer.*` 的旧架构会被拒绝加载。
- **bf16 需要 CUDA**：CPU 上会回退到 fp32；`chat.py` 当前未使用 autocast。
- **`--compile` 是实验性的**：平台不支持时会打印信息并回退。
- **`layer_hops` / `anchor_after_hops` 是遗留配置**：当前排列路由不使用任意跳数或自环。
- **仓库未提供 LICENSE 文件**：如需复用代码，请先确认授权方式。

## 相关文件

- 模型实现：[`model.py`](./model.py)
- 训练脚本：[`train.py`](./train.py)
- 单轮推理：[`run.py`](./run.py)
- 多轮对话：[`chat.py`](./chat.py)
- SFT 数据工具：[`sft_data.py`](./sft_data.py)
- 参数计算：[`param_calculator.py`](./param_calculator.py)
- 架构示意图：[`assets/MoA.svg`](./assets/MoA.svg)、[`assets/FSRM.svg`](./assets/FSRM.svg)

仓库地址：<https://github.com/yauntyour/MoLA>
