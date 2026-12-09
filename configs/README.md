# Mini-Qwen4-MoE 模型配置文件字段说明与原版 Qwen4 对比手册

> **说明**：`mini_qwen4_moe_80m.json` 和 `mini_qwen4_moe_160m.json` 保持纯标准 JSON（不含注释键，与 Hugging Face 原生 `config.json` 格式完全一致），所有字段含义、原版 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 精确参数对照及修改影响统一维护在本文档中。

---

## 一、基础骨架参数（决定容量与显存主轴）

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `model_type` | `qwen4_moe_text` | `qwen4_moe_text` | `qwen4_moe_text` | `transformers>=5.27.0` 原生文本骨架类型；**禁止修改**，否则 `AutoModelForCausalLM` 无法识别 |
| `vocab_size` | `248,320` | `6,400` | `6,400` | 词表大小（加载时自动对齐 `len(tokenizer)`）；改大会显著增加 Embedding/LM Head 参数与显存 |
| `hidden_size` | `2,048` | `640` | `512` | 隐藏维 $d_{\text{model}}$，**全局杠杆最大**：改大时参数与算力近似按**平方**增长；须同步保持 `ple_embed_dim == hidden_size` |
| `num_hidden_layers` | `40` | `12` | `8` | Decoder 总层数；线性增减参数/显存/耗时，须严格等于 `len(layer_types)`，建议为 `full_attention_interval` 整数倍 |
| `full_attention_interval` | `4` | `4` | `4` | 混合注意力周期（3 层 DeltaNet + 1 层 QSA）；改小→长文回忆更强但显存增，改大→吞吐更快但长程检索略降 |
| `layer_types` | 3:1 × 10 | 3:1 × 3 | 3:1 × 2 | 逐层显式指定 `linear_attention` / `full_attention`；**硬约束**：长度必须等于 `num_hidden_layers` |

---

## 二、QSA 稀疏全注意力参数（`full_attention` 层）

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `num_attention_heads` | `16` | `10` | `8` | Query 头数；**硬约束**：必须被 `num_key_value_heads` 整除（注：原版 `16×256=4096=2×hidden_size` 做了 Q 维度扩展，Mini 版对齐 `hidden_size` 省显存） |
| `num_key_value_heads` | `2` | `2` | `2` | GQA 的 KV 头数；越小推理 KV Cache 显存越省、生成越快，越大表达力略增但显存变大 |
| `head_dim` | `256` | `64` | `64` | 单头维度；Mini 版取 `64` 对 FlashAttention/Triton 更友好，改大需同步留意显存与 `partial_rotary_factor` |
| `attention_bias` | `false` | `false` | `false` | QKV 线性层偏置；保持 `false` 与官方一致 |
| `attention_dropout` | `0.0` | `0.0` | `0.0` | 注意力 Dropout；预训练为 `0.0`，极小数据过拟合时可试 `0.05~0.1` |
| `output_gate_type` | `sigmoid` | `sigmoid` | `sigmoid` | Qwen4 特色 Attention 输出门控，抑制 Attention Sink 异常激活；建议保持 `sigmoid` |
| `indexer_n_heads` / `indexer_kv_heads` | `4 / 1` | `4 / 1` | `4 / 1` | QSA 稀疏索引器（Lightning Indexer）的 Q/KV 头数；保持轻量 `4/1` 即可 |
| `indexer_head_dim` | `128` | `64` | `64` | QSA 索引器单头维；决定稀疏选块打分精度与轻量计算开销 |
| `indexer_budget` | `2,048` | `512` | `256` | QSA 每次稀疏注意力保留的 Top-K token 预算；序列超出时触发稀疏裁剪，改大→长文召回更准但算力/显存上升 |
| `indexer_compress_ratio` | `4` | `4` | `4` | QSA 历史块压缩倍率；越大索引越快但粗粒度越强，建议保持 `4` |

---

## 三、Gated DeltaNet 线性注意力参数（`linear_attention` 层）

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `linear_conv_kernel_dim` | `4` | `4` | `4` | 局部短因果卷积核宽（Short Conv1D）；捕捉局部 n-gram，`causal-conv1d` 对 `2~4` 最优 |
| `linear_num_key_heads` / `linear_key_head_dim` | `16 / 128` | `4 / 64` | `4 / 64` | DeltaNet Key 头数与维度；决定恒定大小递推状态矩阵 $H \times d_k \times d_v$ 的记忆容量与显存 |
| `linear_num_value_heads` / `linear_value_head_dim` | `32 / 128` | `8 / 64` | `8 / 64` | DeltaNet Value 头数与维度；**硬约束**：Value 头数应为 Key 头数整数倍（原版与 Mini 均为 `2:1`），改大增状态容量与显存 |
| `mamba_ssm_dtype` | `"float32"` | `"float32"` | `"float32"` | 线性状态递推精度；**务必锁定 `float32`**，改低精度在长序列递推下极易溢出 NaN |

---

## 四、GatedResidual（Hyper-Connections 4流超连接）参数

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `hc_count` | `4` | `4` | `4` | 并行残差流数量（经典 Transformer 为 1，Qwen4 为 4）；越大特征混合越深但激活显存按比例上升 |
| `hc_lowrank` | `256` | `80` | `64` | 动态混合权重低秩投影维；按 `hidden_size / 8` 等比例缩放，改大略增动态混合表达力与参数 |

---

## 五、PLE / Engram（每层 N-gram 词组哈希查表）参数

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `ple_layer_ids` | `[2]` | `[2]` | `[2]` | 注入 PLE 查表的层号（1-based，第 2 层）；增加层数会成倍扩大 PLE 参数；多模态必须保留 `ple_input_ids` 图像占位隔离 |
| `ple_embed_dim` | `2,048` | `640` | `512` | PLE 查表输出维；**硬约束**：必须等于 `hidden_size` |
| `ple_conv_kernel_size` | `4` | `4` | `4` | PLE 空洞深度卷积核宽；建议保持 `4` |
| `ngram_size` | `3` | `3` | `3` | 最大 N-gram 长度（2-gram + 3-gram）；改大会拉长短语窗口但增大碰撞压力 |
| `heads_per_ngram` | `8` | `4` | `4` | 每个 N-gram 的多头素数哈希数；越多碰撞越少，需能整除内部每头维度 |
| `ngram_vocab_size_base` | `10,000,000` | `32,768` | `16,384` | 哈希桶基数（原版 1000 万桶 ≈ 20.5B 静态记忆表）；**高性价比知识杠杆**：调大几乎**不增加计算量（FLOPs）**，只增加静态查表参数与显存/内存占用 |
| `make_ngram_vocab_size_divisible_by` | `512` | `128` | `128` | 桶容量按 128/512 对齐（Tensor Core 友好） |
| `split_ngram_parts` | `128` | `16` | `16` | 哈希表分片数；大模型用于多卡/CPU 卸载分片，Mini 版取 `16` |

---

## 六、稀疏 + 共享专家 MoE 参数

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `num_experts` | `256` | `16` | `16` | 路由专家总数 $E$；改大→**总参数上升但单 token 算力几乎不变**（显存与优化器状态同步变大，需更多语料喂饱专家） |
| `num_experts_per_tok` | `8` | `2` | `2` | 每 token 激活专家数 $K$；改大→激活参数与训练/推理耗时线性增加 |
| `moe_intermediate_size` | `512` | `320` | `256` | 单路由专家 SwiGLU 中间维；占整模型 60%+ 参数，是调整总参规模最直接的旋钮 |
| `shared_expert_intermediate_size` | `512` | `320` | `256` | 常驻激活的共享专家中间维；稳定通用语言基础能力，改大会直接增加激活参数 |
| `norm_topk_prob` | `true`（默认） | `true` | `true` | 对 Top-K 路由概率重新归一化，提升早期训练稳定性 |
| `output_router_logits` | `false`（推理权重） | `true` | `true` | **训练时须为 `true`** 以自动计算负载均衡 `aux_loss`（推理脚本会自动临时关闭） |
| `router_aux_loss_coef` | `0.001` | `0.001` | `0.001` | 负载均衡损失系数；设 `0` 易引发**专家坍塌**，过大（如 `0.1`）会压制 CE Loss 收敛，推荐 `0.001~0.01` |

---

## 七、激活、归一化、RoPE 与杂项

| 字段 | 官方 `Qwen4-35B-A3B` | `Mini-160M` | `Mini-80M` | 含义与修改影响 |
| :--- | :---: | :---: | :---: | :--- |
| `hidden_act` / `rms_norm_eps` | `silu` / `1e-6` | `silu` / `1e-6` | `silu` / `1e-6` | SwiGLU 激活与 RMSNorm 防除零常数；保持一致 |
| `initializer_range` | `0.02` | `0.02` | `0.02` | 初始化标准差；调太大会引起初始 Loss 爆炸或 T4 FP16 溢出 |
| `max_position_embeddings` | `1,048,576`（1M） | `32,768` | `32,768` | RoPE 最大位置支持上限；不额外占静态显存（实际显存由训练 `max_seq_len` 决定） |
| `rope_parameters.rope_theta` | `10,000,000` | `1,000,000` | `1,000,000` | RoPE 旋转基频；越大越利于百万级长上下文外推 |
| `rope_parameters.partial_rotary_factor` | `0.25` | `0.25` | `0.25` | 仅对前 25% head 维度施加 RoPE；须保证 `int(head_dim * factor)` 为偶数 |
| `tie_word_embeddings` | `false` | `true` | `true` | 输入 Embedding 与 LM Head 是否共享权重；小模型设 `true` 可省词表参数并加速收敛，大模型通常解绑 |
| `use_cache` | `true` | `true` | `true` | 推理时缓存 KV / DeltaNet 状态；训练循环会显式传 `use_cache=False` |

> **官方 `Qwen4-35B-A3B` 另有两项超大规模/原生多模态特性**（Mini 版单卡为精简训练暂未开启）：
> 1. **MTP（Multi-Token Prediction）**：`mtp_num_hidden_layers: 1`，训练时额外预测未来 token 提升表征密度、推理时支持投机解码；
> 2. **3D M-RoPE**：`rope_parameters.mrope_interleaved: true, mrope_section: [11, 11, 10]`，用于原生视频/动态分辨率图文时空位置编码（Mini 版采用轻量的 SigLIP + 2×2 PixelShuffle 49 tokens 路线）。

---

## 八、改参前的黄金检查清单（避免直接报错或炸 Loss）

1. **已训练权重兼容性**：修改任何结构维度（`hidden_size`、`num_hidden_layers`、`num_experts`、`moe_intermediate_size`、`ngram_vocab_size_base` 等）后，**无法加载旧 checkpoint**，必须从头 Pretrain。
2. **整除与对齐硬约束**：
   - `len(layer_types) == num_hidden_layers`
   - `num_attention_heads % num_key_value_heads == 0`
   - `ple_embed_dim == hidden_size`
   - `max(ple_layer_ids) <= num_hidden_layers`（1-based 编号）
   - `int(head_dim * partial_rotary_factor) % 2 == 0`
3. **Colab 显存不够时优先调训练超参，再缩模型**：
   - 先在 `recipes/*.yaml` 里开 `model.gradient_checkpointing: true`、减小 `train.batch_size` 并增大 `train.accumulation_steps`；
   - 若仍 OOM，再按顺序缩小 `num_hidden_layers`（`12 → 8`）→ `moe_intermediate_size` → `hidden_size`。
