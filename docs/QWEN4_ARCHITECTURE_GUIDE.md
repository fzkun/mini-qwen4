# 🧠 Qwen4-MoE / Mini-Qwen4-MoE 架构深度解析指南

本文档面向希望**彻底读懂 Qwen4-MoE 架构**的开发者，结合 `transformers 5.27.0` 原生源码（`modeling_qwen4_moe.py`）与本仓库的缩小版配置 [mini_qwen4_moe_80m.json](../configs/mini_qwen4_moe_80m.json)，逐层拆解 **Qwen4-35B-A3B** 的五大核心创新，并与经典 **Qwen3 / MiniMind-3** 做直观对比。

> 🎨 **配套交互式架构图**：下载或在浏览器直接打开 [architecture_visualizer.html](./architecture_visualizer.html)，可点击任意模块查看张量维度、数学公式、源码行号，还能实时体验 **PLE / Engram N-gram 哈希查表模拟器**！

---

## 1. 宏观总览：Qwen4 相比 Qwen3 到底改了什么？

经典 Decoder-Only Transformer（如 Llama 3 / Qwen3 / MiniMind-3）的核心公式非常简单：`RMSNorm → GQA Attention → Residual → RMSNorm → SwiGLU/MoE → Residual`。

但当上下文拉长到 **100 万 tokens**、模型规模走向百亿稀疏 MoE 时，传统架构遇到三个瓶颈：
1. **每层全注意力 KV Cache 与 $O(N^2)$ 计算爆炸**；
2. **单条残差流信息拥挤**（所有层共享一个 `D` 维向量通道）；
3. **浅层词法记忆与深层推理混在一起**（浪费宝贵的 Attention/FFN 算力去记“固定短语/实体名”）。

**Qwen4-MoE** 用一套极其优雅的组合拳同时解决了这三个问题：

| 维度 | Qwen3 / MiniMind-3 | Mini-Qwen4-MoE-80M（本仓库） | 官方 Qwen4-35B-A3B |
| :--- | :--- | :--- | :--- |
| **注意力机制** | 每层标准 GQA | **3:1 混合**：6 层 Gated DeltaNet + 2 层 QSA | **3:1 混合**：30 层 Gated DeltaNet + 10 层 QSA |
| **残差连接** | 单流残差 `[B, T, D]` | **4 流 GatedResidual** `[B, T, 4×512]` | **4 流 GatedResidual** `[B, T, 4×2048]` |
| **条件记忆 (Engram/PLE)** | 无 | **第 2 层注入 PLE**（2/3-gram, 8 哈希头, 9.75M） | **第 2 层注入 PLE**（2/3-gram, 16 哈希头, ~20.5B） |
| **前馈网络 (MoE)** | Dense 或 4 选 1 MoE | **16 选 2 路由专家 + 共享专家** | **256 选 8 路由专家 + 共享专家** |
| **总参数 / 激活参数** | 64M / 64M | **79.7M / A35.7M** | **35B / A3.8B**（+ 20.5B PLE） |

---

## 2. 端到端数据流（以 Mini-Qwen4-MoE-80M 为例）

```text
input_ids [B, T]  (6,400 词表)
    │
    ├─► Token Embedding ──► [B, T, 512]
    │        └─► 复制/展开到 4 条超连接流 ──► hyper_states [B, T, 4 × 512 = 2048]
    │
    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  8 层 Decoder Stack (每 4 层为 1 个周期：3×Linear + 1×QSA)            │
│                                                                      │
│  Layer 0 (idx=0): GatedDeltaNet + SparseMoE                          │
│  Layer 1 (idx=1): ⭐ PLE/Engram (第2层注入!) → GatedDeltaNet + MoE   │
│  Layer 2 (idx=2): GatedDeltaNet + SparseMoE                          │
│  Layer 3 (idx=3): Qwen Sparse Attention (QSA) + SparseMoE            │
│  Layer 4 (idx=4): GatedDeltaNet + SparseMoE                          │
│  Layer 5 (idx=5): GatedDeltaNet + SparseMoE                          │
│  Layer 6 (idx=6): GatedDeltaNet + SparseMoE                          │
│  Layer 7 (idx=7): Qwen Sparse Attention (QSA) + SparseMoE            │
└──────────────────────────────────────────────────────────────────────┘
    │
    ▼
Final GatedResidual (4流聚合回单流) ──► [B, T, 512] ──► RMSNorm ──► LM Head ──► logits [B, T, 6400]
```

> 注：源码中 `ple_layer_ids = [2]` 是 **1-based 编号**（`layer_idx + 1 in config.ple_layer_ids`），所以实际挂在第 2 个 Decoder 层（0-based `layer_idx = 1`）。

---

## 3. 五大核心模块逐一拆解

### 模块一：GatedResidual（多流门控残差 / Hyper-Connections）
- **源码位置**：`modeling_qwen4_moe.py` -> `Qwen4MoeTextGatedResidual`（L1494–L1522）
- **核心思想**：把传统单条 `[B, T, D]` 残差通道扩宽为 `hc_count = 4` 条并行残差流 `[B, T, 4D]`。每个子层（Attention 或 MoE）之前**按内容动态加权汇聚**成单流 `[B, T, D]` 去算，算完之后再**按门控权重广播回写**到 4 条流里。
- **核心计算**：
  1. 分组 RMSNorm：`h_norm = GroupRMSNorm(H, group_size=D)`，维度 `[B, T, 4D]`
  2. 低秩瓶颈生成输入混合权重（`4D → hc_lowrank → 4D`）：
     $$W_{\text{in}} = \sigma\!\left(W_{\text{up}}\,\text{SiLU}\!\left(\frac{W_{\text{down}}\,h_{\text{norm}}}{4}\right)\right) \in [B, T, 4, D]$$
  3. 聚合得到子层输入：
     $$x = \frac{1}{4}\sum_{c=1}^{4} W_{\text{in},c} \odot h_{\text{norm},c} \in [B, T, D]$$
  4. 计算子层输出 $y = \text{Block}(x) \in [B, T, D]$，并用门控标量 $\alpha = 2\,\sigma\!\left(\frac{W_{\text{inj}}\,h_{\text{norm}}}{4}\right) \in [B, T, 4]$ 注入回各条流：
     $$H' = H + \text{Flatten}(\alpha \odot y)$$
- **工程收益**：几乎不增加 Attention/MoE 主干计算量，却大幅缓解深层梯度消失、表示坍塌与 MoE 训练不稳定。

---

### 模块二：PLE / Engram 层（Per-Layer N-gram Embedding 条件记忆）
- **源码位置**：`modeling_qwen4_moe.py` -> `Qwen4MoeTextNGramEmbedding`（L796–L909）& `Qwen4MoeTextPLELayer`（L912–L991）
- **核心思想**：用极低算力（$O(1)$ 哈希查表）把“局部高频词组 / 实体 / 语法搭配”的静态记忆卸载到一张独立的大 Embedding 表里，让后面的 Attention 和 MoE 专注做逻辑与长程推理。
- **详细步骤**：
  1. **N-gram 滑窗（不跨文档）**：对原始离散 `input_ids` 取 2-gram $(t_{i-1}, t_i)$ 与 3-gram $(t_{i-2}, t_{i-1}, t_i)$，遇到 `eos_token_id` 自动截断重置；自回归推理时用 `cache` 缓存前 `ngram_size - 1 = 2` 个 token。
  2. **多头素数取模 XOR 哈希（无需静态 N-gram 词典）**：
     $$\text{hash}_h(t) = \left(\bigoplus_{p=0}^{n-1} (t_{i-p} \cdot m_p)\right) \bmod P_h + \text{offset}_h$$
     其中 $P_h$ 是每个哈希头互不相同的素数桶大小（`ngram_vocab_size_base` 之后的连续素数），避免不同头发生相同哈希碰撞。
  3. **查表拼接**：每个头查出一个 `head_dim_per_ngram` 向量，拼成 `embeddings` `[B, T, ple_embed_dim]`（Mini-Qwen4 为 `8 × 64 = 512`）。
  4. **上下文门控 + 空洞卷积注入**：
     - 投影得到 4 流的 `key` 和共享 `value`，与当前 `hidden_states` 点积算门控：
       $$g = \text{sign}(s)\sqrt{|s|},\quad v_{\text{gated}} = \sigma(g) \odot v$$
     - 经过空洞深度卷积 `Conv1d(kernel=4, dilation=3)` 融合局部词法上下文，残差加到第 2 层 `hidden_states`。
- **为什么推理超省显存/算力**：查表仅依赖 `input_ids`，与隐藏状态解耦，大模型部署时可整表卸载到 **CPU 内存** 异步预取，几乎零 GPU 计算开销。

---

### 模块三：Gated DeltaNet（`linear_attention`，占 3/4 层数）
- **源码位置**：`modeling_qwen4_moe.py` -> `Qwen4MoeTextGatedDeltaNet`（L461–L650）
- **核心思想**：把传统随序列长度线性膨胀的 KV Cache，压缩成一个**固定大小的状态矩阵** $S_t \in \mathbb{R}^{d_k \times d_v}$，实现 $O(N)$ 线性复杂度训练与 $O(1)$ 恒定显存推理。
- **Delta 更新规则（带门控遗忘 + 误差修正）**：
  - 输入先经短因果卷积 `causal_conv1d(kernel=4)` 提取局部 n-gram 特征，再投影出 $q_t, k_t, v_t$、遗忘衰减门 $\alpha_t \in (0,1)$ 和写入步长 $\beta_t \in (0,1)$；
  - 状态更新核心（相比普通线性注意力多了一项“先擦除旧记忆再写入新差值”的 Delta Rule）：
    $$S_t = \alpha_t S_{t-1} + \beta_t\, k_t \left(v_t - (\alpha_t S_{t-1})^\top k_t\right)^\top$$
    $$o_t = S_t^\top q_t$$
  - 最后经 `RMSNormGated`（SiLU 门控归一化）输出。
- **硬件加速提示**：Ampere/Ada/Hopper（`sm >= 80`）可启用 `chunk_gated_delta_rule`（`flash-linear-attention`）+ `causal_conv1d` 融合算子；T4（`sm_75`）自动走纯 PyTorch 回退路径（注意 FP16 需用 `GradScaler(init_scale=1024)` 防止 `A_log`/`dt_bias` 初期溢出）。

---

### 模块四：Qwen Sparse Attention / QSA（`indexed_attention`，每 4 层 1 层）
- **源码位置**：`modeling_qwen4_moe.py` -> `Qwen4MoeTextQSAIndexer`（L1295–L1401）& `Qwen4MoeTextAttention`（L1402–L1493）
- **核心思想**：纯线性注意力擅长局部/中等记忆，但长程精确检索（大海捞针）仍需要全局注意力。Qwen4 每 4 层放 1 层 **QSA**：
  1. **Compressed Block Indexer**：用轻量级多头索引器（`indexer_compress_ratio=4`）对压缩后的 Key 块打分，只挑出 Top-`indexer_budget`（官方 2048 块）最相关的历史块做精确注意力，从而支撑 **100 万 token** 超长上下文；
  2. **Partial RoPE（`partial_rotary_factor = 0.25`）**：只对每个 head 的前 25% 维度施加旋转位置编码，其余维度保留位置无关内容匹配；
  3. **Sigmoid Output Gate（`output_gate_type = "sigmoid"`）**：在注意力输出后乘上一层输入相关的 Sigmoid 门控，抑制注意力 sink 噪声。

---

### 模块五：细粒度稀疏 MoE + 共享专家（`Qwen4MoeTextSparseMoeBlock`）
- **源码位置**：`modeling_qwen4_moe.py` -> `Qwen4MoeTextExperts` / `Qwen4MoeTextTopKRouter` / `Qwen4MoeTextSparseMoeBlock`（L668–L795）
- **结构**：
  - **路由专家（Routed Experts）**：每个 token 由 Router 选出概率最高的 Top-K 个细粒度 SwiGLU 专家（Mini-Qwen4 为 `16 选 2`，官方为 `256 选 8`），支持 `norm_topk_prob=True` 归一化权重；
  - **共享专家（Shared Expert）**：一个常驻激活的 SwiGLU 专家 + 门控系数，专门承载所有 token 通用的语言知识，让路由专家更专注于细分领域；
  - **负载均衡损失（`aux_loss`）**：`output_router_logits=True` 时，`Qwen4MoeForCausalLM` 自动计算并按 `router_aux_loss_coef = 0.001` 加进 `out.loss`，防止所有 token 坍塌到少数专家。

---

## 4. 推荐源码阅读路线（从易到难）

如果你想直接对照源码精读，建议按以下顺序打开 `modeling_qwen4_moe.py`：
1. **全局入口**：`Qwen4MoeTextDecoderLayer`（L1525）→ 看清一层内 `PLE → GatedResidual → Attn/DeltaNet → GatedResidual → MoE` 的完整顺序；
2. **多流残差**：`Qwen4MoeTextGatedResidual`（L1494）→ 仅 30 行代码，非常精炼；
3. **Engram / PLE 查表**：`Qwen4MoeTextNGramEmbedding`（L796）→ `Qwen4MoeTextPLELayer`（L912）；
4. **稀疏 MoE**：`Qwen4MoeTextSparseMoeBlock`（L728）；
5. **混合注意力**：`Qwen4MoeTextGatedDeltaNet`（L461）与 `Qwen4MoeTextQSAIndexer`（L1295）。
