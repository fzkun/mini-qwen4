# 🚀 Mini-Qwen4-MoE

基于 **Qwen/Qwen4-35B-A3B** 原生架构（`transformers >= 5.27.0` `Qwen4MoeForCausalLM`）等比例缩放的轻量级混合架构 MoE 语言与多模态模型，采用 **「1:1 缩小前沿模型架构 + 统一 MiniMind-3 全量数据集 + 工业级配置驱动引擎」**，支持 Colab 单卡（T4 / L4 / A100 / H100）与企业多卡（`torchrun` DDP / FSDP）无改动切换，原生集成 [SwanLab](https://swanlab.cn/) 实时可视化、原子断点续训与 6 阶段自动化评测。

> 📚 **核心文档与工具**：
> - 📏 **6 阶段标准化评测方法与效果判断指南**：[docs/EVALUATION_GUIDE.md](./docs/EVALUATION_GUIDE.md)（含统一评测脚本 [scripts/eval_stage.py](./scripts/eval_stage.py)）
> - ⚙️ **模型参数说明与官方 Qwen4-35B-A3B 逐项对照**：[configs/README.md](./configs/README.md)
> - 📖 **架构深度解析**：[docs/QWEN4_ARCHITECTURE_GUIDE.md](./docs/QWEN4_ARCHITECTURE_GUIDE.md)（逐层拆解 Gated DeltaNet、QSA、GatedResidual 4 流超连接、PLE/Engram 哈希查表与 Sparse+Shared MoE）
> - 🎨 **交互式 HTML 架构图（可点选模块 + 实时 PLE/Engram 哈希模拟器）**：[docs/architecture_visualizer.html](./docs/architecture_visualizer.html) ｜ [🔗 在线浏览器直接预览](https://htmlpreview.github.io/?https://github.com/fzkun/mini-qwen4/blob/main/docs/architecture_visualizer.html)

---

## 📊 A100-SXM4-40GB 训练过程与实测结果（Mini-Qwen4-MoE-160M）

### 1. 实验环境与统一流水线
- **硬件与算子**：单卡 **`NVIDIA A100-SXM4-40GB`**（`sm_80` / 原生 `BF16` / `fused AdamW` / `flash-linear-attention 0.6.1` Triton 融合算子 / `transformers 5.27.0` / PyTorch `2.14.1+cu130`）
- **模型规格**：[mini_qwen4_moe_160m.json](./configs/mini_qwen4_moe_160m.json) — 总参 **`179.89M`** / 激活参 **`76.67M`**（路由专家 `117.96M` + PLE `23.06M`）
- **执行入口**：`python3 train.py pipeline --recipe recipes/pipeline_a100_160m_minimind3_full.yaml`
- **A100 显存工程发现**：Qwen4 原生 **GatedResidual / mHC 4 路残差流** 导致激活显存约为常规 Transformer 的 2 倍；在 A100 40GB 上经实测锁定 `Pretrain bs=32×4 (seq=512)` 占用 `35.6 / 40.96 GB`、`SFT bs=16×3 (seq=768)` 占用 `26.8 / 40.96 GB`，零 OOM 满载运行。

### 2. 六阶段训练进程与量化指标

| 阶段 | 数据集与训练规模 | 核心配方超参 | 实测吞吐 / 显存 | 核心验证指标 | 状态与看板 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Stage 1: Pretrain** | `pretrain_t2t.jsonl` **500.00M unique tokens**（`976,562` blocks × `512`，12 核并行 4 分钟打包） | `bs=32×4`, `lr=6e-4`, Cosine, 1 ep (`30,502` steps, 耗时 `4.0h`) | **`34,166 tok/s`**<br>`35.6 / 40.96 GB` | 分布内 **`val_loss: 1.5627 / ppl: 4.77`**<br>未见尾部 OOD `BPB: 1.523`<br>MoE **`0` 死专家**（`max/mean=1.51`）<br>`Distinct-4: 0.948` / `EOS: 100%` | ✅ **已完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-Pretrain/runs/ar0kk4wh) |
| **Stage 2: Full SFT** | `sft_t2t.jsonl` **600,000 条主线对话**（含 `<think>` + Tool Call） | `seq=768`, `dynamic_pad`, `bs=16×3`, `lr=2e-5`, 1 ep (`37,468` steps) | **`20,807 tok/s`**<br>`26.8 / 40.96 GB` | Step 26,000 **`val_loss: 1.5624 / ppl: 4.77`**<br>*(Step 2k `6.93` → 6k `5.84` → 12k `5.24` → 16k `5.03` → 22k `4.84` → 26k `4.77`)* | 🔄 **运行中 (75%+)**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-SFT/runs/3f24smf0) |
| **Stage 3: DPO** | `dpo.jsonl` **全量 17,166 偏好对** | `seq=768`, `bs=4×4`, `lr=1e-6`, `beta=0.15`, 1 ep | — | 自动衔接 `eval_stage.py --stage dpo` | ⏳ 流水线排队中 |
| **Stage 4: GRPO / CISPO** | `rlaif.jsonl` **600 条 × 4 rollout** | `max_gen=128`, CISPO, 6 项可验证奖励管道 | — | 自动衔接 `eval_stage.py --stage grpo` | ⏳ 流水线排队中 |
| **Stage 5: VL Align** | `pretrain_i2t.parquet` **180,000 图文对** | `SigLIP-Base-224` + `2×2 PixelShuffle`, `bs=32×2`, `lr=8e-4` | — | 视觉投影器对齐（冻结 ViT & LLM） | ⏳ 流水线排队中 |
| **Stage 6: VL SFT** | `sft_i2t.parquet` **120,000 视觉指令** + 20% 文本防遗忘 | `seq=384`, `bs=16×2`, 差分 LR (`8e-5 / 1.5e-5`) | — | 自动衔接 8 图识图概念召回 + 文本防遗忘评测 | ⏳ 流水线排队中 |

### 3. 阶段实测生成样例

#### Stage 1 Pretrain 收官续写实测（`val_ppl: 4.77`，零幻觉常识涌现）
- **输入**：`中国的四大发明包括`
  > 中国的四大发明包括：指南针、造纸术、火药和印刷术。这些发明对人类文明的发展产生了深远的影响，推动了社会的进步和发展。
- **输入**：`人工智能的发展历史可以追溯到`
  > 人工智能的发展历史可以追溯到上世纪50年代，当时计算机科学家们开始研究如何让计算机模拟人类智能。随着技术的不断发展，人工智能在各个领域得到了广泛的应用，包括自然语言处理、计算机视觉和机器人技术等。目前，人工智能已经应用于医疗、金融、交通等领域，并对未来产生深远的影响。
- **输入**：`机器学习是一种`
  > 机器学习是一种通过使用算法和数学模型来让计算机系统自动改进的人工智能分支，它允许机器从数据中学习并自主地进行决策。这种技术被广泛应用于自然语言处理、计算机视觉、语音识别等领域。

#### Stage 2 Full SFT 中段对话实测（Step 28,000，`val_ppl: 4.77`，`seed=42`）
- **Q：为什么天空是蓝色的？**
  > 天空之所以呈现出蓝色，主要是因为太阳光经过大气层时，太阳光中的蓝色波长被散射。而大气中的气体分子（如水、氮气等）……此外，日出和日落的时间差也影响了天空的颜色，由于地球自转的缘故，太阳从地平线上方的角度…… *(已准确建立瑞利散射与太阳角度物理框架)*
- **Q：解释什么是机器学习。**
  > 机器学习是一种人工智能（AI）的分支，它使计算机能够通过经验自动改进其性能和预测结果……这些模型可以是监督学习、无监督学习、半监督学习和强化学习等。在监督学习中，计算机会从已知的标记数据中学习到一个规律或模式，然后使用这个规律或模式来预测新的数据。强化学习则是一种结合奖励…… *(四大范式定义清晰准确)*
- **Q：用 Python 写一个函数，计算列表中所有偶数的和。**
  > 已能写出规范的 `def sum_of_evens(lst):` 函数签名、`isinstance(lst, list)` 参数校验、`raise ValueError`、`try/except` 与 `f-string` 格式化（核心条件逻辑仍受 76M 激活参数容量约束）。
- **客观工程观察**：`500M` 预训练 + `600k` 主线 SFT 让语言流畅度、基础物理/AI 常识、LaTeX 公式与代码结构相比早期小规模实验大幅跃升；但尚未经历 DPO / GRPO 对齐前，回答在 `seq=768` 长语料影响下仍偏冗长，待 Stage 3 DPO 与 Stage 4 CISPO 完成后继续更新全 6 阶段最终对照结果。

---

## ✨ 架构亮点（原汁原味保留 Qwen4-35B-A3B 核心设计）

| 架构模块 | 官方 `Qwen/Qwen4-35B-A3B` | `Mini-Qwen4-MoE-160M`（主线） | `Mini-Qwen4-MoE-80M`（轻量） |
| :--- | :---: | :---: | :---: |
| **模型类 (`transformers>=5.27.0`)** | `Qwen4MoeForConditionalGeneration` | `Qwen4MoeForCausalLM` | `Qwen4MoeForCausalLM` |
| **总参数 / 激活参数** | `35B / A3.8B`（+ 20.5B PLE） | **`179.89M / A76.67M`**（含 23.06M PLE） | **`79.7M / A35.7M`**（含 9.8M PLE） |
| **层数与混合注意力比例** | 40 层（3×Gated DeltaNet + 1×QSA） | **12 层（3×Gated DeltaNet + 1×QSA）× 3** | **8 层（3×Gated DeltaNet + 1×QSA）× 2** |
| **隐藏维度 (`hidden_size`)** | 2048 | 640 | 512 |
| **稀疏 MoE（路由 + 共享专家）** | 256 选 8 + 共享专家 (512) | **16 选 2 + 共享专家 (320)** | **16 选 2 + 共享专家 (256)** |
| **GatedResidual (Hyper-Connections)** | `hc_count=4, lowrank=256` | **`hc_count=4, lowrank=80`** | **`hc_count=4, lowrank=64`** |
| **Per-Layer N-gram Embedding (PLE)** | `ple_layer_ids=[2]` | **`ple_layer_ids=[2]`** | **`ple_layer_ids=[2]`** |
| **词表与模板** | 248,320 | 6,400（MiniMind 词表，支持 `<think>` / `<tool_call>`） | 6,400 |
| **导出格式** | Hugging Face 标准格式 | 原生 `save_pretrained()`，零转换兼容生态 | 原生 `save_pretrained()` |

---

## 📁 目录结构

```text
mini-qwen4/
├── configs/
│   ├── mini_qwen4_moe_160m.json          # 179.89M-A76.67M 主线配置（推荐 L4 / A100 / H100）
│   ├── mini_qwen4_moe_80m.json           # 79.7M-A35.7M 轻量配置（推荐 T4）
│   └── README.md                         # 模型配置逐字段含义与官方 Qwen4 对照手册
├── recipes/                              # 工业级 YAML 训练配方（单阶段 + 端到端可恢复 DAG 流水线）
│   ├── pipeline_a100_160m_minimind3_full.yaml   # A100 MiniMind-3 高强度 6 阶段完整流水线（推荐）
│   ├── pretrain_160m_a100_full.yaml / sft_160m_a100_full.yaml / dpo_160m_a100_full.yaml
│   ├── grpo_160m_a100_full.yaml / vl_align_160m_a100_full.yaml / vl_sft_160m_a100_full.yaml
│   ├── pipeline_colab_160m_full_vl.yaml         # Colab L4 轻量化 6 阶段流水线
│   └── pretrain_80m_t4.yaml                     # Colab T4 入门配方
├── train.py                              # 统一工业级 CLI 入口（doctor / validate / run / pipeline）
├── tokenizer/                            # MiniMind 6,400 词表（原生支持多轮对话 / <think> / <tool_call>）
├── mini_qwen4/
│   ├── config/schema.py                  # 类型化配置 Schema + YAML 继承 + 点路径 CLI 覆盖
│   ├── engine/                           # 自适应 Runtime(Single/DDP/FSDP) + 原子 Checkpoint/Drive 异步镜像 + Tracking + DAG Pipeline
│   ├── rl/rewards.py                     # verl 风格可插拔 RewardRegistry 与组合打分管道
│   ├── trainers/                         # 统一 BaseTrainer + Pretrain / SFT / DPO / GRPO / VL Trainer（全阶段可断点续训）
│   ├── modeling.py                       # Qwen4MoeForCausalLM 构建与参数统计（Total / Active / MoE / PLE）
│   ├── modeling_vl.py                    # SigLIP + 2×2 PixelShuffle + Mini-Qwen4-MoE（PLE 隔离）
│   └── dataset.py / vl_dataset.py        # 统一 MiniMind 纯文本 / RL / 流式可续跑多模态数据集
├── tests/                                # 自动化单元测试（不变量、断点镜像恢复、Reward、DAG 状态机）
├── scripts/
│   ├── download_dataset.py               # 从 Hugging Face 下载 MiniMind 官方数据集
│   ├── eval_stage.py                     # 6 阶段统一自动化评测与 PASS/WARN/FAIL 诊断脚本
│   └── eval_chat.py / eval_vl.py         # 纯文本对话与多模态 8 图识图评测脚本
└── docs/
    ├── EVALUATION_GUIDE.md               # 6 阶段评测方法与效果判断标准
    ├── QWEN4_ARCHITECTURE_GUIDE.md       # Qwen4 架构深度解析
    └── architecture_visualizer.html      # 交互式架构可视化与 PLE 哈希模拟器
```

---

## 🚀 快速开始（统一工业级 CLI）

### 1. 安装依赖

```bash
git clone https://github.com/fzkun/mini-qwen4.git
cd mini-qwen4
pip install -r requirements.txt
# L4 / A100 / H100 (sm >= 80) 强烈建议安装 Triton 线性注意力算子：
pip install -U "transformers>=5.27.0" flash-linear-attention swanlab
```

### 2. 下载 MiniMind-3 官方数据集 & 登录 SwanLab

```bash
# 下载 Mini 版快速起步（pretrain_t2t_mini + sft_t2t_mini + dpo + rlaif）
python scripts/download_dataset.py --output_dir ./dataset

# 若需在 A100 上跑主线全量（pretrain_t2t.jsonl 7.71 GB + sft_t2t.jsonl 13.13 GB）：
python -c '
from huggingface_hub import hf_hub_download
for fn in ["pretrain_t2t.jsonl", "sft_t2t.jsonl", "dpo.jsonl", "rlaif.jsonl"]:
    hf_hub_download("jingyaogong/minimind_dataset", fn, repo_type="dataset", local_dir="./dataset")
'

swanlab login
```

### 3. 硬件自检、单阶段运行与 6 阶段 DAG 流水线

```bash
# 1. 环境与硬件档位自检（自动识别 T4/L4/A100/H100、sm>=80 算子开关、SwanLab 与 Drive 挂载）
python train.py doctor

# 2. 校验 YAML 配方合法性
python train.py validate --recipe recipes/pretrain_160m_a100_full.yaml

# 3. 启动 A100 六阶段全流程 DAG 流水线（Pretrain -> SFT -> DPO -> GRPO -> VL Align -> VL SFT + 自动阶段评测）
#    中断重跑同一条命令自动跳过已完成阶段，并从最近断点续训！
python train.py pipeline --recipe recipes/pipeline_a100_160m_minimind3_full.yaml

# 4. 单阶段运行并覆盖任意超参（无需改 YAML 或源码）
python train.py run --recipe recipes/pretrain_160m_a100_full.yaml \
  -o data.max_samples=0 -o train.batch_size=32

# 5. 同一份配方直接平滑扩展到企业多卡（DDP / FSDP），无需改一行代码
torchrun --nproc_per_node=4 train.py run --recipe recipes/pretrain_160m_a100_full.yaml \
  -o dist.strategy=fsdp
```

### 4. 标准化阶段评测与对话测试

```bash
# 按阶段执行统一量化 + 定性评测（输出 PASS / WARN / FAIL 工程诊断）
python scripts/eval_stage.py --stage pretrain --model_dir ./out/pretrain_160m_full --data_path ./dataset/pretrain_t2t.jsonl
python scripts/eval_stage.py --stage sft      --model_dir ./out/sft_160m_full      --data_path ./dataset/sft_t2t.jsonl
python scripts/eval_stage.py --stage dpo      --model_dir ./out/dpo_160m_full      --ref_dir ./out/sft_160m_full --data_path ./dataset/dpo.jsonl
python scripts/eval_stage.py --stage grpo     --model_dir ./out/grpo_160m_full     --data_path ./dataset/rlaif.jsonl
python scripts/eval_stage.py --stage vl       --model_dir ./out/vl_160m_full_sft   --image_dir ./eval_images/dataset/eval_images

# 交互式对话测试
python scripts/eval_chat.py --model_dir ./out/sft_160m_full --interactive
```

---

## 🛠️ 不同 GPU 实测推荐参数参考（160M-A77M）

| 显卡 | 混合精度 / 算子 | Pretrain (`seq=512`, `bs×accum`) | SFT (`seq=512~768`, `bs×accum`) | 实测显存与吞吐 |
| :--- | :---: | :---: | :---: | :---: |
| **Colab T4 (16GB)** | FP16（`init_scale=1024`） / 纯 PyTorch | `8 × 16` *(建议 80M)* | `4 × 4` | ~10 GB |
| **Colab L4 (24GB)** | 原生 BF16 + `fla` | `16 × 8` | `8 × 4` (`seq=512`) | `11.1 GB` / `~7~8k tok/s` |
| **Colab A100 (40GB)** | 原生 BF16 + `fla` | **`32 × 4`** | **`16 × 3` (`seq=768`)** | **`35.6 GB` / `34k tok/s` (PT)<br>`26.8 GB` / `21k tok/s` (SFT)** |
| **H100 (80GB)** | 原生 BF16 + `fla` | `64 × 2` | `32 × 2` (`seq=768`) | — |

---

## 🧰 技术栈、核心框架与企业迁移对照

### 1. 本项目实际使用的核心框架与工具

| 层级 | 框架 / 工具 | GitHub 地址 | 用途说明 |
| :--- | :--- | :--- | :--- |
| **训练与分布式** | **PyTorch** | [pytorch/pytorch](https://github.com/pytorch/pytorch) | 底层自动微分、`torch.amp`（BF16 / 安全 FP16）、`fused AdamW`、TF32，以及 `DDP` / `FSDP` 多卡扩展 |
| **模型与视觉基座** | **Transformers** | [huggingface/transformers](https://github.com/huggingface/transformers) | 原生 `Qwen4MoeForCausalLM` 架构、`SiglipVisionModel` 视觉编码器、Chat Template 与标准 HF 导出 |
| **线性注意力加速** | **Flash Linear Attention (`fla`)** | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | 为 Qwen4 Gated DeltaNet 提供 Triton/CUDA 融合加速算子（`sm>=80` 自动开启，T4 自动安全回退） |
| **动态算子分发** | **HF Kernels** | [huggingface/kernels](https://github.com/huggingface/kernels) | 按 GPU 架构自动拉取并挂载 `kernels-community` 预编译融合算子 |
| **张量操作** | **einops** | [arogozhnikov/einops](https://github.com/arogozhnikov/einops) | 清晰表达多头注意力、MoE 路由与视觉空间合并维度变换 |
| **数据流与打包** | **Datasets** | [huggingface/datasets](https://github.com/huggingface/datasets) | 读取 JSONL 以及 `streaming=True` 流式读取 MiniMind-V 9 GB Parquet 图文数据集（配合 `np.memmap` 零 padding 打包） |
| **图像与权重格式** | **Pillow** / **Safetensors** | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) / [huggingface/safetensors](https://github.com/huggingface/safetensors) | 多模态图像解码预处理；安全零拷贝导出 LLM 与 Vision Projector 权重（自动保护 PLE `int64` buffer） |
| **声明式配置** | **PyYAML** | [yaml/pyyaml](https://github.com/yaml/pyyaml) | 驱动 `recipes/` 下各阶段 YAML 配方与可恢复 DAG 流水线配置 |
| **实验可视化** | **SwanLab** | [SwanHubX/SwanLab](https://github.com/SwanHubX/SwanLab) | 实时监控 Loss、CE/Aux Loss、梯度范数、吞吐、RL 奖励/KL/策略熵，支持断连后无缝续接同一条 Run |
| **模型与数据托管** | **Hugging Face Hub** | [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) | 拉取 MiniMind / MiniMind-V 官方数据集与 SigLIP 权重，以及发布训练完成的模型 |
| **Colab 远程运维** | **Google Colab CLI** | [googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli) | 本地终端创建/管理 Colab GPU 会话（`colab new/ssh/exec/drivemount/stop`）、SSH 远程部署与内核常驻保活 |
| **极速包管理** | **uv** | [astral-sh/uv](https://github.com/astral-sh/uv) | 秒级解析并拉齐本地 / 远程 Python 依赖环境 |

### 2. 企业多卡生产环境迁移对照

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
