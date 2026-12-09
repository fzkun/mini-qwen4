# 🚀 Mini-Qwen4-MoE

基于 **Qwen4-35B-A3B** 原生架构（`transformers >= 5.27.0` `Qwen4MoeForCausalLM`）等比例缩放的极轻量级混合架构 MoE 语言模型，直接复用 [MiniMind](https://github.com/jingyaogong/minimind) 开源数据集与 6,400 词表分词器，支持单卡（Colab T4 / L4 / A100 / H100）快速从零预训练（Pretrain）与指令微调（SFT），并原生接入 [SwanLab](https://swanlab.cn/) 训练可视化与断点续训。

> 📚 **架构学习资料、训练报告 & 在线权重**：
> - 🤗 **Hugging Face 纯文本权重（Pretrain / SFT / RL）**：[`fzkun/mini-qwen4-moe-80m`](https://huggingface.co/fzkun/mini-qwen4-moe-80m)（`main`=SFT，`pretrain`=预训练，`rl`=DPO+GRPO）
> - 🖼️ **Hugging Face 多模态识图权重（SigLIP + Mini-Qwen4-MoE）**：[`fzkun/mini-qwen4-vl-moe-80m`](https://huggingface.co/fzkun/mini-qwen4-vl-moe-80m)
> - 📊 **T4 全 6 阶段实测训练曲线与评测报告**：[docs/TRAINING_REPORT.md](./docs/TRAINING_REPORT.md)
> - 📏 **6 阶段标准化评测方法与效果判断指南**：[docs/EVALUATION_GUIDE.md](./docs/EVALUATION_GUIDE.md)（含一键评测脚本 [scripts/eval_stage.py](./scripts/eval_stage.py)）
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
│   ├── mini_qwen4_moe_160m.json    # 160M-A72M（推荐 L4 / A100 / H100）
│   └── README.md                   # 模型配置逐字段含义与改参影响说明手册
├── recipes/                        # 工业级 YAML 训练配方（单阶段 + 端到端可断点续跑 DAG 流水线）
│   ├── pretrain_80m_t4.yaml / pretrain_160m_l4.yaml
│   ├── sft_160m_l4.yaml / dpo_160m_l4.yaml / grpo_160m_l4.yaml
│   ├── vl_align_160m_l4.yaml / vl_sft_160m_l4.yaml
│   └── pipeline_colab_160m_full_vl.yaml
├── train.py                        # 统一工业级 CLI 入口（doctor / validate / run / pipeline）
├── tokenizer/                      # MiniMind 6,400 词表（原生支持多轮对话 / <think> / <tool_call>）
├── mini_qwen4/
│   ├── config/schema.py            # 类型化配置 Schema + YAML 继承 + 点路径 CLI 覆盖
│   ├── engine/                     # 硬件自适应 Runtime(Single/DDP/FSDP) + 原子 Checkpoint/Drive 异步镜像 + Tracking + DAG Pipeline
│   ├── rl/rewards.py               # verl 风格可插拔 RewardRegistry 与组合打分管道
│   ├── trainers/                   # 统一 BaseTrainer + Pretrain / SFT / DPO / GRPO / VL Trainer（全阶段可断点续训）
│   ├── modeling.py                 # Qwen4MoeForCausalLM 构建与参数统计（Total / Active / MoE / PLE）
│   ├── modeling_vl.py              # SigLIP + 2×2 PixelShuffle + Mini-Qwen4-MoE（PLE 隔离）
│   ├── dataset.py / vl_dataset.py  # 统一 MiniMind 纯文本 / RL / 流式可续跑多模态数据集
│   └── trainer_utils.py            # 向后兼容工具
├── trainer/                        # 保留原有单脚本入口（100% 向后兼容）
├── tests/                          # 自动化单元测试（不变量、断点镜像恢复、Reward、DAG 状态机）
├── scripts/
│   ├── download_dataset.py         # 从 Hugging Face 下载 MiniMind 官方数据集
│   ├── eval_stage.py               # 6 阶段统一自动化评测与 PASS/WARN/FAIL 诊断脚本
│   └── eval_chat.py / eval_vl.py   # 纯文本对话与多模态 8 图识图评测脚本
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

### 3.5 工业级统一入口（推荐：YAML 配方 + 自动 Drive 镜像 + 抢占保护 + 多卡无缝扩展）

```bash
# 1. 环境与硬件档位自检（自动识别 T4/L4/A100/H100、sm>=80 算子开关、SwanLab 与 Drive 挂载）
python train.py doctor

# 2. 单阶段训练（Colab 单卡自动按硬件选 BF16/安全 FP16，支持任意点路径覆盖参数）
python train.py run --recipe recipes/pretrain_160m_l4.yaml \
  -o checkpoint.mirror_dir=/content/drive/MyDrive/mini_qwen4_160m_vl_backup \
  -o checkpoint.from_resume=true

# 3. 同一份配方直接平滑扩展到企业多卡（DDP / FSDP），无需改一行代码
torchrun --nproc_per_node=4 train.py run --recipe recipes/pretrain_160m_l4.yaml \
  -o dist.strategy=fsdp

# 4. 端到端可恢复 DAG 流水线（Pretrain -> SFT -> [DPO/GRPO] -> VL Align -> VL SFT + 自动评测）
#    Colab 断连重开后重跑同一条命令，自动跳过已完成阶段并从 Drive 断点续跑中断阶段！
python train.py pipeline --recipe recipes/pipeline_colab_160m_full_vl.yaml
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

## 🧰 技术栈、核心框架与企业迁移对照

本项目采用 **「1:1 缩小前沿模型架构 + 统一 MiniMind 纯文本/多模态数据集 + 工业级配置驱动引擎」** 的方式组织训练全链路（Pretrain → SFT → DPO → GRPO/CISPO → VL Align → VL SFT）：

### 1. 本项目实际使用的核心框架与工具

| 层级 | 框架 / 工具 | GitHub 地址 | 用途说明 |
| :--- | :--- | :--- | :--- |
| **训练与分布式** | **PyTorch** | [pytorch/pytorch](https://github.com/pytorch/pytorch) | 底层自动微分、`torch.amp`（BF16 / 安全 FP16）、`fused AdamW`、TF32、`torch.compile`，以及 `DDP` / `FSDP` 多卡扩展 |
| **模型与视觉基座** | **Transformers** | [huggingface/transformers](https://github.com/huggingface/transformers) | 原生 `Qwen4MoeForCausalLM` 架构、`SiglipVisionModel` 视觉编码器、Chat Template 与标准 HF 导出 |
| **线性注意力加速** | **Flash Linear Attention (`fla`)** | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | 为 Qwen4 Gated DeltaNet 提供 Triton/CUDA 融合加速算子（`sm>=80` 自动开启，T4 自动安全回退） |
| **动态算子分发** | **HF Kernels** | [huggingface/kernels](https://github.com/huggingface/kernels) | 按 GPU 架构自动拉取并挂载 `kernels-community` 预编译融合算子 |
| **张量操作** | **einops** | [arogozhnikov/einops](https://github.com/arogozhnikov/einops) | 清晰表达多头注意力、MoE 路由与视觉空间合并维度变换 |
| **数据流与打包** | **Datasets** | [huggingface/datasets](https://github.com/huggingface/datasets) | 高效读取 JSONL 以及 `streaming=True` 流式读取 MiniMind-V 9 GB Parquet 图文数据集（配合 `np.memmap` 零 padding 打包） |
| **图像与权重格式** | **Pillow** / **Safetensors** | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) / [huggingface/safetensors](https://github.com/huggingface/safetensors) | 多模态图像解码预处理；安全零拷贝导出 LLM 与 Vision Projector 权重（自动保护 PLE `int64` buffer） |
| **声明式配置** | **PyYAML** | [yaml/pyyaml](https://github.com/yaml/pyyaml) | 驱动 `recipes/` 下各阶段 YAML 配方与可恢复 DAG 流水线配置 |
| **实验可视化** | **SwanLab** | [SwanHubX/SwanLab](https://github.com/SwanHubX/SwanLab) | 实时监控 Loss、CE/Aux Loss、梯度范数、吞吐、RL 奖励/KL/策略熵，支持断连后无缝续接同一条 Run |
| **模型与数据托管** | **Hugging Face Hub** | [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) | 拉取 MiniMind / MiniMind-V 官方数据集与 SigLIP 权重，以及发布训练完成的模型 |
| **Colab 远程运维** | **Google Colab CLI** | [googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli) | 本地终端创建/管理 Colab GPU 会话（`colab new/ssh/exec/drivemount/stop`）、SSH 远程部署与 Kernel 保活 |
| **极速包管理** | **uv** | [astral-sh/uv](https://github.com/astral-sh/uv) | 秒级解析并拉齐 Colab / 本地 Python 训练依赖环境 |

### 2. 企业多卡生产环境迁移对照

本仓库 `mini_qwen4/` 自研的工业级引擎层（YAML 配方、Single/DDP/FSDP Runtime、原子 Checkpoint/镜像、DAG 编排、可插拔 RewardRegistry）专门对齐企业框架设计，迁移到多机多卡集群时可直接对应衔接：

| 生产阶段 | 工业界主流框架 | GitHub 地址 | 典型用途 |
| :--- | :--- | :--- | :--- |
| **多卡 SFT / 多模态 VLM** | **ms-swift** / **LLaMA-Factory** | [modelscope/ms-swift](https://github.com/modelscope/ms-swift) / [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Qwen/Qwen-VL/MoE 多卡全参 & LoRA、动态分辨率、Packing、Megatron-SWIFT |
| **规模化在线 RL（GRPO/Agent）** | **verl** | [volcengine/verl](https://github.com/volcengine/verl) | Ray + vLLM/SGLang 高并发 Rollout + FSDP/Megatron 混合调度 + 可验证 Reward |
| **超大规模预训练（尤其 MoE）** | **Megatron-LM** / **TorchTitan** | [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) / [pytorch/torchtitan](https://github.com/pytorch/torchtitan) | 5D 并行（DP/TP/PP/CP/EP）、FP8 混合精度与高 MFU 集群训练 |
| **多模态自动化评测** | **VLMEvalKit** | [open-compass/VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | MMBench / MMMU / DocVQA / OCRBench / HallusionBench 标准化打分 |
| **高吞吐推理部署** | **vLLM** | [vllm-project/vllm](https://github.com/vllm-project/vllm) | 生产级 OpenAI 兼容多模态与 MoE 推理服务部署 |

---

## 🙏 致谢

- 架构来源：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & Hugging Face `transformers`
- 数据集与词表来源：[jingyaogong/minimind](https://github.com/jingyaogong/minimind)
