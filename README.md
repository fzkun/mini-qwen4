# 🚀 Mini-Qwen4-MoE

基于 **Qwen4-35B-A3B** 原生架构（`transformers >= 5.27.0` `Qwen4MoeForCausalLM`）等比例缩放的极轻量级混合架构 MoE 语言模型，直接复用 [MiniMind](https://github.com/jingyaogong/minimind) 开源数据集与 6,400 词表分词器，支持单卡（Colab T4 / L4 / A100 / H100）快速从零预训练（Pretrain）与指令微调（SFT），并原生接入 [SwanLab](https://swanlab.cn/) 训练可视化与断点续训。

> 📚 **架构学习资料、训练报告 & 在线权重**：
> - 🤗 **Hugging Face 纯文本权重（Pretrain / SFT / RL）**：[`fzkun/mini-qwen4-moe-80m`](https://huggingface.co/fzkun/mini-qwen4-moe-80m)（`main`=SFT，`pretrain`=预训练，`rl`=DPO+GRPO）
> - 🖼️ **Hugging Face 多模态识图权重（SigLIP + Mini-Qwen4-MoE）**：[`fzkun/mini-qwen4-vl-moe-80m`](https://huggingface.co/fzkun/mini-qwen4-vl-moe-80m)
> - 📊 **T4 全 6 阶段实测训练曲线与评测报告**：[docs/TRAINING_REPORT.md](./docs/TRAINING_REPORT.md)
> - 📖 **架构深度解析**：[docs/QWEN4_ARCHITECTURE_GUIDE.md](./docs/QWEN4_ARCHITECTURE_GUIDE.md)（逐层拆解 Gated DeltaNet、QSA、GatedResidual 4 流超连接、PLE/Engram 哈希查表与 Sparse+Shared MoE）
> - 🎨 **交互式 HTML 架构图（可点选模块 + 实时 PLE/Engram 哈希模拟器）**：[docs/architecture_visualizer.html](./docs/architecture_visualizer.html) ｜ [🔗 在线浏览器直接预览](https://htmlpreview.github.io/?https://github.com/fzkun/mini-qwen4/blob/main/docs/architecture_visualizer.html)

---

## 📈 T4 单卡实测训练曲线（Pretrain → Full SFT）

![Mini-Qwen4-MoE Training Curves](./docs/assets/training_curves.png)

> 单张 Colab Tesla T4（启用 Sequence Packing + Dynamic Padding，总计约 2.6 小时）：Pretrain Loss `8.80 → 2.4135`（3,858 万真实 tokens），Full SFT Loss 收敛至 `1.2838`（最低 `1.0945`，8 万条真实对话），详细评测样例见 [docs/TRAINING_REPORT.md](./docs/TRAINING_REPORT.md)。

---

## ✨ 架构亮点（原汁原味保留 Qwen4-35B-A3B 核心设计）

| 架构模块 | 官方 `Qwen/Qwen4-35B-A3B` | `Mini-Qwen4-MoE-80M`（默认） | `Mini-Qwen4-MoE-160M` |
| :--- | :---: | :---: | :---: |
| **模型类 (`transformers>=5.27.0`)** | `Qwen4MoeForConditionalGeneration` | `Qwen4MoeForCausalLM` | `Qwen4MoeForCausalLM` |
| **总参数 / 激活参数** | `35B / A3.8B`（+ 20.5B PLE） | **`79.7M / A35.7M`**（含 9.8M PLE） | **`~158M / A72M`** |
| **层数与混合注意力比例** | 40 层（3×Gated DeltaNet + 1×QSA） | **8 层（3×Gated DeltaNet + 1×QSA）× 2** | **12 层（3×Gated DeltaNet + 1×QSA）× 3** |
| **隐藏维度 (`hidden_size`)** | 2048 | 512 | 640 |
| **稀疏 MoE（路由 + 共享专家）** | 256 选 8 + 共享专家 (512) | **16 选 2 + 共享专家 (256)** | **16 选 2 + 共享专家 (320)** |
| **GatedResidual (Hyper-Connections)** | `hc_count=4, lowrank=256` | **`hc_count=4, lowrank=64`** | **`hc_count=4, lowrank=80`** |
| **Per-Layer N-gram Embedding (PLE)** | `ple_layer_ids=[2]` | **`ple_layer_ids=[2]`** | **`ple_layer_ids=[2]`** |
| **词表与模板** | 248,320 | 6,400（MiniMind 词表，支持 `<think>` / `<tool_call>`） | 6,400 |
| **导出格式** | Hugging Face 标准格式 | 原生 `save_pretrained()`，零转换兼容生态 | 原生 `save_pretrained()` |

---

## 📁 目录结构

```text
mini-qwen4/
├── configs/
│   ├── mini_qwen4_moe_80m.json     # 80M-A36M（推荐单卡 T4 / L4）
│   └── mini_qwen4_moe_160m.json    # 160M-A72M（推荐 L4 / A100 / H100）
├── tokenizer/                      # MiniMind 6,400 词表（原生支持多轮对话 / <think> / <tool_call>）
├── mini_qwen4/
│   ├── modeling.py                 # Qwen4MoeForCausalLM 构建与参数统计（Total / Active / MoE / PLE）
│   ├── dataset.py                  # 兼容 MiniMind pretrain_t2t(_mini) 与 sft_t2t(_mini)
│   └── trainer_utils.py            # Cosine LR、自动混合精度 (BF16/安全FP16)、断点续训、DDP
├── trainer/
│   ├── train_pretrain.py           # 阶段一：预训练脚本（原生 SwanLab + 断点续训 + HF 导出）
│   └── train_sft.py                # 阶段二：全量指令微调脚本
├── scripts/
│   ├── download_dataset.py         # 从 Hugging Face 下载 MiniMind 官方数据集
│   └── eval_chat.py                # 模型推理与对话评测脚本
└── notebooks/
    └── mini_qwen4_colab.ipynb      # Colab 一键训练与评测 Notebook
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/fzkun/mini-qwen4.git
cd mini-qwen4
pip install -r requirements.txt
```

> 💡 **可选算子加速**：在 L4 / A100 / H100 上可额外安装 `causal-conv1d` 与 `flash-linear-attention`，显著加速 Gated DeltaNet；未安装时 `transformers` 会自动回退到纯 PyTorch 实现并正确运行。

### 2. 下载 MiniMind 官方数据集

```bash
python scripts/download_dataset.py --output_dir ./dataset
```

默认下载 `pretrain_t2t_mini.jsonl`（~1.18 GB，127 万条）与 `sft_t2t_mini.jsonl`（~1.66 GB，90.5 万条）。

### 3. （可选）登录 SwanLab 记录训练曲线

```bash
swanlab login
```

### 4. 阶段一：预训练（Pretrain）

```bash
cd trainer

# 快速验证通路（仅截取前 200 条真实样本）
python train_pretrain.py --max_samples 200 --epochs 1 --log_interval 5 --use_swanlab

# 正式全量训练（T4 推荐 batch=8 × accum=16；L4/A100 可加大 batch 并开启 --use_compile 1）
python train_pretrain.py \
  --config_path ../configs/mini_qwen4_moe_80m.json \
  --data_path ../dataset/pretrain_t2t_mini.jsonl \
  --epochs 2 --batch_size 8 --accumulation_steps 16 \
  --max_seq_len 512 --learning_rate 5e-4 \
  --log_interval 100 --save_interval 500 \
  --use_swanlab --swanlab_project Mini-Qwen4-Pretrain
```

中断恢复只需追加 `--from_resume 1`（会自动恢复优化器、步数及同一条 SwanLab 曲线）。

### 5. 阶段二：全量指令微调（Full SFT）

```bash
cd trainer

python train_sft.py \
  --from_pretrained ../out/pretrain \
  --data_path ../dataset/sft_t2t_mini.jsonl \
  --epochs 2 --batch_size 4 --accumulation_steps 4 \
  --max_seq_len 768 --learning_rate 1e-5 \
  --log_interval 100 --save_interval 500 \
  --use_swanlab --swanlab_project Mini-Qwen4-SFT
```

### 6. 推理与对话测试

```bash
# 运行内置测试题
python scripts/eval_chat.py --model_dir ./out/sft

# 命令行交互对话（支持 --open_thinking 1 开启思考模式）
python scripts/eval_chat.py --model_dir ./out/sft --interactive
```

---

## 🛠️ 不同 GPU 推荐参数参考

| 显卡 | 混合精度 | Pretrain (`batch × accum`) | SFT (`batch × accum`) | `num_workers` |
| :--- | :---: | :---: | :---: | :---: |
| **Colab T4 (16GB)** | FP16（安全 `init_scale=1024`） | `8 × 16` | `4 × 4` | `2` |
| **Colab L4 (24GB)** | 原生 BF16 | `16 × 8` | `8 × 2` | `4` |
| **A100 / H100 (40–80GB)** | 原生 BF16 + `--use_compile 1` | `32 × 4` | `16 × 1` | `8` |

---

## 🙏 致谢

- 架构来源：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & Hugging Face `transformers`
- 数据集与词表来源：[jingyaogong/minimind](https://github.com/jingyaogong/minimind)
