# Mini-Qwen4-MoE 模型配置文件字段说明与调参影响手册

> **说明**：标准 JSON 不支持 `//` 注释，因此在 `mini_qwen4_moe_80m.json` 和 `mini_qwen4_moe_160m.json` 中使用 `_comment_*` 作为分组内联备注；[modeling.py](../mini_qwen4/modeling.py) 在构建 `Qwen4MoeTextConfig` 时会自动剥离所有 `_` 开头的键，**不会污染导出的 Hugging Face `config.json`**。

---

## 一、基础骨架参数（决定容量与显存主轴）

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `model_type` | `qwen4_moe_text` | `qwen4_moe_text` | `transformers>=5.27.0` 原生模型类型 | **禁止修改**，否则 `AutoModelForCausalLM` 无法识别 Qwen4-MoE 类 |
| `vocab_size` | `6400` | `6400` | 词表大小（加载时会自动对齐 `len(tokenizer)`） | 须与分词器匹配；改大（如换成 15w 词表）会显著增加 Embedding 与 LM Head 参数量和显存 |
| `hidden_size` | `512` | `640` | 隐藏层维度 $d_{\text{model}}$ | **全局杠杆最大**：改大时参数量与计算量近似按**平方**增长；修改时须同步保持 `ple_embed_dim == hidden_size`，且通常同步放大 `num_attention_heads` 与 `hc_lowrank` |
| `num_hidden_layers` | `8` | `12` | Transformer 总层数 | 线性增加参数量、显存和单步耗时；须严格等于 `len(layer_types)`，并建议为 `full_attention_interval`（4）的整数倍 |
| `full_attention_interval` | `4` | `4` | 混合注意力周期（每 4 层插 1 层 QSA 全注意力） | 改小（更多 `full_attention`）→ 长程回忆更强但长序列显存/耗时上升；改大（更多 `linear_attention`）→ 吞吐更快但长文精确检索略降 |
| `layer_types` | 3:1 × 2 | 3:1 × 3 | 逐层显式指定 `linear_attention` 或 `full_attention` | **硬约束**：列表长度必须严格等于 `num_hidden_layers`，否则初始化直接报错 |

---

## 二、QSA 稀疏全注意力参数（`full_attention` 层）

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `num_attention_heads` | `8` | `10` | Query 注意力头数 | **硬约束**：必须能被 `num_key_value_heads` 整除；通常 `num_attention_heads * head_dim == hidden_size` |
| `num_key_value_heads` | `2` | `2` | GQA 的 KV 头数 | 越小 → 推理 KV Cache 显存越省、生成越快；越大（趋近 Q 头数）→ 表达力略升但显存增大 |
| `head_dim` | `64` | `64` | 单头维度 | 建议保持 `64`（FlashAttention / Triton 算子最友好）；改大需同步调整 `hidden_size` |
| `attention_bias` | `false` | `false` | QKV 线性层是否带偏置 | 保持 `false` 与官方 Qwen4 对齐；改 `true` 略增极少参数 |
| `attention_dropout` | `0.0` | `0.0` | 注意力 Dropout | 预训练通常 `0.0`；极小数据集过拟合时可尝试 `0.05~0.1` |
| `output_gate_type` | `sigmoid` | `sigmoid` | Qwen4 特色 Attention 输出门控 | 保留 `sigmoid` 以防 Attention Sink 异常激活；改动会影响训练稳定性 |
| `indexer_n_heads` / `indexer_kv_heads` / `indexer_head_dim` | `4 / 1 / 64` | `4 / 1 / 64` | QSA 稀疏索引器（Lightning Indexer）的轻量头配置 | 决定稀疏选块打分精度与开销；一般保持轻量 `4/1/64` 即可 |
| `indexer_budget` | `256` | `512` | QSA 每次稀疏注意力保留的 Top-K token 预算 | 序列超过该长度时触发稀疏裁剪；改大 → 长文召回更准但显存/算力增加；训练 `max_seq_len <= budget` 时等价于稠密注意力 |
| `indexer_compress_ratio` | `4` | `4` | QSA 索引压缩倍率 | 越大索引越快但粗粒度越强，建议保持 `4` |

---

## 三、Gated DeltaNet 线性注意力参数（`linear_attention` 层）

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `linear_conv_kernel_dim` | `4` | `4` | 局部短卷积核宽度（Short Conv1D） | 捕捉局部 n-gram 连续特征；建议保持 `4`（`causal-conv1d` 优化宽度为 2–4） |
| `linear_num_key_heads` / `linear_key_head_dim` | `4 / 64` | `4 / 64` | DeltaNet Key 状态头数与维度 | 决定递推状态矩阵大小 $H \times d_k \times d_v$；改大会增加激活显存与状态容量 |
| `linear_num_value_heads` / `linear_value_head_dim` | `8 / 64` | `8 / 64` | DeltaNet Value 头数与维度 | **硬约束**：`linear_num_value_heads` 应为 `linear_num_key_heads` 的整数倍；越大线性层记忆容量越强，但每步显存同步增大 |
| `mamba_ssm_dtype` | `"float32"` | `"float32"` | DeltaNet 递推状态的数值精度 | **强烈建议锁定 `float32`**！改为 `float16`/`bfloat16` 极易在长序列递推中触发梯度爆炸 / NaN |

---

## 四、GatedResidual（Hyper-Connections 超连接）参数

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `hc_count` | `4` | `4` | 并行残差流数量（经典 Transformer 为 1，Qwen4 为 4） | 改大提升特征混合深度，但激活值显存近似按流数比例增加；改为 `1` 退化接近普通残差 |
| `hc_lowrank` | `64` | `80` | 动态路由矩阵的低秩投影维度 | 通常取 `hidden_size / 8`；改大略增参数与动态混合表达力 |

---

## 五、PLE / Engram（每层 N-gram 词组哈希查表）参数

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `ple_layer_ids` | `[2]` | `[2]` | 在哪几层注入 PLE 查表（0-indexed，层索引须 `< num_hidden_layers`） | 放多个层（如 `[2, 6]`）会成倍增加 PLE 参数量；注意多模态训练时必须保留 `ple_input_ids` 图像占位隔离 |
| `ple_embed_dim` | `512` | `640` | PLE 嵌入维度 | **硬约束**：必须等于 `hidden_size` |
| `ple_conv_kernel_size` | `4` | `4` | PLE 后的局部卷积核大小 | 保持 `4` 即可 |
| `ngram_size` | `3` | `3` | 哈希查表的最大 N-gram 长度（2-gram + 3-gram） | 改大（如 4）可记更长固定搭配，但碰撞率与词表需求上升 |
| `heads_per_ngram` | `4` | `4` | 每个 N-gram 使用的多头哈希数量 | 越多哈希碰撞越少，但查表维度需被其整除 |
| `ngram_vocab_size_base` | `16384` | `32768` | 哈希桶基数 | **高性价比知识杠杆**：翻倍可让静态实体/短语记忆容量翻倍，**几乎不增加单步推理计算量（FLOPs）**，只增加显存/权重体积（80M 占 9.8M，160M 占 23.1M） |
| `make_ngram_vocab_size_divisible_by` | `128` | `128` | 桶大小对齐到 128 倍数（Tensor Core 友好） | 建议保持 `128` |
| `split_ngram_parts` | `16` | `16` | N-gram 嵌入分片数 | 需整除内部表划分，建议保持 `16` |

---

## 六、稀疏 + 共享专家 MoE 参数

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `num_experts` | `16` | `16` | 路由专家总数 $E$ | 增大 → **总参数量大幅上升，但单 token 计算量几乎不变**（显存/优化器状态变大，需要更多数据才能把所有专家喂饱） |
| `num_experts_per_tok` | `2` | `2` | 每 token 激活的路由专家数 $K$ | 增大 → 激活参数量与训练/推理耗时线性增加，模型单步容量更强 |
| `moe_intermediate_size` | `256` | `320` | 单个路由专家 SwiGLU 中间维 | 直接决定路由专家参数量（占整模型 60%+）；每涨 25% 约增 30–50M 总参 |
| `shared_expert_intermediate_size` | `256` | `320` | 始终激活的共享专家中间维 | 保障通用语言基础能力，减少专家路由抖动；改大会直接增加激活参数量 |
| `norm_topk_prob` | `true` | `true` | 对 Top-K 路由权重重新归一化 | 保持 `true` 有助于训练早期梯度幅度稳定 |
| `output_router_logits` | `true` | `true` | 前向是否输出路由 logits 计算负载均衡损失 | **训练时务必保持 `true`**（推理脚本会自动临时关闭以省算力） |
| `router_aux_loss_coef` | `0.001` | `0.001` | 负载均衡辅助损失权重 | 设为 `0` 容易引发**专家坍塌**（所有 token 挤进 1–2 个专家）；过大（如 `0.1`）会干扰语言建模 CE Loss；推荐 `0.001~0.01` |

---

## 七、激活、归一化、RoPE 与杂项

| 字段 | 80M | 160M | 含义 | 修改后会影响什么 |
| :--- | :---: | :---: | :--- | :--- |
| `hidden_act` | `silu` | `silu` | SwiGLU 激活函数 | 保持 `silu` 与 Qwen4 一致 |
| `rms_norm_eps` | `1e-06` | `1e-06` | RMSNorm 防除零常数 | 保持 `1e-6` |
| `initializer_range` | `0.02` | `0.02` | 权重正态初始化标准差 | 改太大（如 `0.1`）会导致初始 Loss 爆炸或 T4 FP16 溢出 |
| `max_position_embeddings` | `32768` | `32768` | RoPE 支持的最大位置长度 | 不额外占静态显存（实际显存由训练 `max_seq_len` 决定） |
| `rope_parameters.rope_theta` | `1000000.0` | `1000000.0` | RoPE 旋转基频 | `1e6` 适合长上下文扩展；纯短文本（≤512）改 `10000` 也可 |
| `rope_parameters.partial_rotary_factor` | `0.25` | `0.25` | 仅对前 25% head 维度施加 RoPE | Qwen4 原生设计，保留剩余维度用于内容注意力；须保证 `head_dim * partial_rotary_factor` 为偶数 |
| `tie_word_embeddings` | `true` | `true` | 输入 Embedding 与 LM Head 共享权重 | 小模型设 `true` 可省约 `vocab_size × hidden_size` 参数并加快收敛 |
| `use_cache` | `true` | `true` | 默认推理开启 KV / DeltaNet 状态缓存 | 训练循环会显式传 `use_cache=False`，保持 `true` 方便推理 |

---

## 八、改参前的黄金检查清单（避免直接报错或炸 Loss）

1. **已训练权重兼容性**：修改任何结构维度（`hidden_size`、`num_hidden_layers`、`num_experts`、`moe_intermediate_size`、`ngram_vocab_size_base` 等）后，**无法加载旧 checkpoint**，必须从头开始 Pretrain。
2. **整除与对齐硬约束**：
   - `len(layer_types) == num_hidden_layers`
   - `num_attention_heads % num_key_value_heads == 0`
   - `ple_embed_dim == hidden_size`
   - `max(ple_layer_ids) < num_hidden_layers`
   - `int(head_dim * partial_rotary_factor) % 2 == 0`
3. **Colab 显存不够时优先调训练超参，再缩模型**：
   - 先在 YAML 配方里开启 `model.gradient_checkpointing: true`、减小 `train.batch_size` 并增大 `train.accumulation_steps`；
   - 若仍 OOM，再按顺序缩小 `num_hidden_layers`（如 `12 → 8`）→ `moe_intermediate_size` → `hidden_size`。
