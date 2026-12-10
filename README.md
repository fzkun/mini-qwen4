# 🚀 Mini-Qwen4-MoE & Mini-Qwen4-280M-Omni

基于 **Qwen/Qwen4-35B-A3B** 原生架构（`transformers >= 5.27.0` `Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`）等比例缩放的轻量级 **原生统一全模态 MoE 模型**，完整复现大厂全链路训练范式：**「原生统一多模态架构 + 高质量多领域预训练 + 联合多模态 Mid-Training + 统一多模态 & Tool-Use SFT + 可验证 GRPO + 真实沙箱 Multi-Turn Agentic RL」**。

支持 Colab 单卡（T4 / L4 / A100 / H100）与企业多卡（`torchrun` DDP / FSDP）无改动切换，原生集成 [SwanLab](https://swanlab.cn/) 实时看板、原子断点续训与 Gradio 交互式实测台。

> 📚 **在线模型权重、专属数据集、永久体验空间与核心文档**：
> - 🌐 **魔搭永久在线 3-Tab 体验空间（对话 + Function Call 沙箱 + 原生识图）**：[`modelscope.cn/studios/a412657308/mini-qwen4-280m-omni`](https://modelscope.cn/studios/a412657308/mini-qwen4-280m-omni)
> - 🌟 **v2.1 官方原生统一多模态权重（`pretrain` / `midtrain` / `sft` / `grpo` / `v2.1` / `main`）**：[Hugging Face `fzkun/mini-qwen4-280m-omni`](https://huggingface.co/fzkun/mini-qwen4-280m-omni) ｜ [魔搭 `a412657308/mini-qwen4-280m-omni`](https://modelscope.cn/models/a412657308/mini-qwen4-280m-omni)
> - 📦 **v2 专属 7 子集全链路训练集（12 GB Parquet）**：[Hugging Face `fzkun/mini-qwen4-omni-dataset`](https://huggingface.co/datasets/fzkun/mini-qwen4-omni-dataset) ｜ [魔搭 `a412657308/mini-qwen4-omni-dataset`](https://modelscope.cn/datasets/a412657308/mini-qwen4-omni-dataset)
> - 🦙 **v1 轻量 160M 纯文本 / Ollama 一键运行（`Q8_0` 221 MB / `BF16` 369 MB）**：[`ollama.com/fzkun/mini-qwen4-moe-160m`](https://ollama.com/fzkun/mini-qwen4-moe-160m) ｜ [`fzkun/mini-qwen4-moe-160m`](https://huggingface.co/fzkun/mini-qwen4-moe-160m) ｜ [`fzkun/mini-qwen4-vl-moe-160m`](https://huggingface.co/fzkun/mini-qwen4-vl-moe-160m)
> - 📏 **标准化评测方法与效果判断指南**：[docs/EVALUATION_GUIDE.md](./docs/EVALUATION_GUIDE.md)
> - ⚙️ **模型参数说明与官方 Qwen4-35B-A3B 逐项对照**：[configs/README.md](./configs/README.md)
> - 📖 **架构深度解析**：[docs/QWEN4_ARCHITECTURE_GUIDE.md](./docs/QWEN4_ARCHITECTURE_GUIDE.md)（Gated DeltaNet、QSA、mHC 4 流超连接、PLE/Engram 哈希查表与 Sparse+Shared MoE）
> - 🎨 **交互式 HTML 架构图**：[docs/architecture_visualizer.html](./docs/architecture_visualizer.html) ｜ [🔗 在线浏览器直接预览](https://htmlpreview.github.io/?https://github.com/fzkun/mini-qwen4/blob/main/docs/architecture_visualizer.html)

---

## 📊 v2 · H100-80GB 官方原生统一多模态训练过程与实测曲线（Mini-Qwen4-280M-Omni）

### 1. 实验环境与统一架构设计
- **硬件与算子**：单卡 **`NVIDIA H100 80GB HBM3`**（`sm_90` / 原生 `BF16` / `fused AdamW` / `flash-linear-attention 0.6.1` / `kernels` / `transformers 5.27.0` / PyTorch `2.14.1+cu130` / 26 核 Xeon / 230 GB RAM）
- **统一模型规格**：[configs/mini_qwen4_omni_280m.json](./configs/mini_qwen4_omni_280m.json) — 原生 **`Qwen4MoeForConditionalGeneration`**
  - 总参数 **`285.85M`** = **语言主干 `247.23M`**（激活参 **`98.60M`**，12 层 3:1 Gated DeltaNet + QSA，16 选 2 MoE + Shared Expert，4 流 mHC，PLE）+ **原生 12 层动态分辨率 Vision Tower `38.61M`**（`16×16` patch + `2×2` 空间合并 + 3D M-RoPE）
  - 彻底告别外挂 SigLIP 拆成两套权重，全流程只训练并导出**一个标准 HF 统一全模态权重目录**
- **训练数据集（自建清洗托管）**：[`fzkun/mini-qwen4-omni-dataset`](https://huggingface.co/datasets/fzkun/mini-qwen4-omni-dataset)（7 个标准 Parquet 子集，脚本 [scripts/prepare_v2_datasets.py](./scripts/prepare_v2_datasets.py) + [scripts/prepare_v2_tool_agentic.py](./scripts/prepare_v2_tool_agentic.py)）
- **一键执行入口**：`python3 train.py pipeline --recipe recipes/pipeline_h100_280m_official_omni.yaml`

### 2. 六阶段训练实时曲线（直接由 H100 全程 `metrics.jsonl` 绘制）

![Mini-Qwen4-280M-Omni H100 6-Stage Training Curves](./docs/assets/omni_280m_training_curves.png)

### 3. 六阶段完整进程与量化指标（总计耗时 **`10h 46m`**，零 OOM 一次跑通）

| 阶段 | 数据集与规模 | 核心超参 | 实测耗时 / 吞吐 / 显存 | 核心量化结果 | 状态与看板 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Stage 0 · 原生视觉塔蒸馏** | `vl_pretrain` **`150,000` 图**（原生 ViT 38.6M ← SigLIP-Base 特征蒸馏，导出零外部依赖） | `bs=128`, `lr=8e-4`, Cosine (`1,172` steps) | **`10m`**<br>`252.5 img/s` / `9.4 GB` | `loss: 0.533 → 0.451`<br>`cosine_sim: 0.00 → 0.550` | ✅ **完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/j6qclojv) |
| **Stage 1 · 高质量预训练** | `pretrain_hq` **`1.50B` tokens**（343 万篇：中文维基 `440M` + `Fineweb-Edu-Chinese 4_5` `442M` + `FineWeb-Edu EN` `260M` + 过滤版 MiniMind `440M`） | `seq=512`, `pack=True`, `bs=40×4`, `lr=5e-4`, 1 ep (`73,125` steps) | **`6h 45m`**<br>**`61,925 tok/s`** / `53.9 GB`<br>GPU 利用率 `95–98%` | 分布内 `val_loss`: `3.029 → 2.209`<br>**`val_ppl: 20.67 → 9.11`**<br>`aux: 1.99` / `gnorm: 0.21` | ✅ **完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/cdarjzd0) |
| **Stage 2 · 联合多模态 Mid-Training** | **`360,000` 混合样本**（50% `vl_pretrain` 图文对 + 50% `pretrain_hq` 维基/教科书，同 batch 混训） | 全参 `285.85M` 解冻，`bs=32×2`, 差分 LR (`vision 3e-5` / `llm 1.2e-4`) | **`72m`**<br>`83.4 samp/s` (`23.9k tok/s`)<br>`47.7 GB` | `loss: 2.403 → 1.947`（EMA `1.93`） | ✅ **完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/7vq2v0jk) |
| **Stage 3 · 统一多模态 + Tool Use SFT** | **`360,000` 混合样本**（65% `sft_clean` 33.1 万干净对话+多轮 `<tool_call>` 轨迹 + 35% `vl_sft` 视觉问答） | 全参 `285.85M` 解冻，`seq=768`, `bs=16×3`, 差分 LR (`vision 1e-5` / `llm 2.5e-5`) | **`103m`**<br>`58.2 samp/s` (`18.1k tok/s`)<br>`48.2 GB` | `loss: 2.41 → 1.578`（最低 `1.213`） | ✅ **完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/ieos91i7) |
| **Stage 4 · 可验证数学/常识 GRPO** | `rl_verifiable` **`600 × 4` CISPO**（算术 + GSM8K + 客观常识，带精确 `ground_truth` 验证器） | `beta=0.05`, `lr=1e-6`, `max_gen=128`, 视觉塔冻结 (`150` steps) | **`11m`**<br>`48.4 GB` | 终步 **`reward: +0.799`**<br>`kl: 0.0039` / `ent: 0.889` | ✅ **完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/48yhqtjs) |
| **Stage 5 · Multi-Turn Agentic Tool RL** | `agentic_rl` **`600 × 4` 双轮真实沙箱环境 CISPO**（Turn 1 `<tool_call>` → AST 沙箱 `<tool_response>` → Turn 2 最终答复，环境 token 全 mask） | `beta=0.05`, `lr=1e-6`, 4 维可验证奖励 (`150` steps) | **`17m`**<br>`48.4 GB` | 峰值 **`reward: +2.950`**<br>`tool_call_rate` 峰值 **`100%`** | ✅ **完成**<br>[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/xnoq5cfq) |

### 4. v1 vs v2 实测质量对比与硬核工程复盘

#### 💬 纯文本对话实测对比（高质量 1.50B 语料 + 清洗 SFT 带来质变）
| 测试题 | 旧版 v1（160M / 500M MiniMind + DPO） | 新版 v2（280M-Omni / 1.50B HQ + 清洗 SFT + GRPO） |
| :--- | :--- | :--- |
| **你好，请介绍一下你自己。** | *“由中国著名作家李白、杜甫等人创作…”* ❌ | *“你好！我是 Mini-Qwen4，一个原生多模态混合专家（MoE）语言模型，采用 Gated DeltaNet + 稀疏注意力架构，支持中文和英文对话、基础推理与编程，也能直接理解图片内容。”* ✅ |
| **1+1等于几？** | *“把一个数的平方乘以另一个数的立方…”* ❌ | **`1 + 1 = 2。`** ✅ |
| **北京是哪个国家的首都？** | *“北京市是中华人民共和国的省份，位于东部沿海…”* ❌ | **`北京是中华人民共和国的首都。`** ✅ |
| **李白是哪个朝代的诗人？** | 身份混乱 ❌ | **`李白（701年—762年）是唐代伟大的浪漫主义诗人，被后人誉为“诗仙”，代表作有《静夜思》《将进酒》等。`** ✅ |
| **写一首关于春天的五言绝句。** | 切英文诗 / 七言散文 ❌ | **`春风拂柳绿，细雨润花红。燕语穿林过，晴光照人心。`** ✅ |
| **Python如何反转一个列表？** | 代码错误 ❌ | 写出可运行的 `def reverse_list(lst): return lst[::-1]` 与正确输出 `[5, 4, 3, 2, 1]` ✅ |

#### 🛠️ 多轮 Tool Use 真实沙箱闭环实测（`@sft` 分支）
- **输入**：`算算 7109*2920`
  - **Turn 1（模型生成）**：
    ```xml
    <tool_call>
    {"name": "calculate_math", "arguments": {"expression": "7109*2920"}}
    </tool_call>
    ```
  - **AST 沙箱执行**：`{"expression": "7109*2920", "result": "20758280"}`
  - **Turn 2（模型最终答复）**：`根据计算工具的结果，7109*2920 等于 20758280。` ✅（8 位数乘法 100% 精确闭环！）

#### 🔍 真实工程复盘与 v2.1 修复成果（[pipeline_h100_280m_v21_fix.yaml](./recipes/pipeline_h100_280m_v21_fix.yaml)）
1. **根治 Stage 5 Agentic RL 的 Reward Hacking（v2.0 → v2.1）**：
   - v2.0 中 [tools_sandbox.py](./mini_qwen4/rl/tools_sandbox.py) 对缺参工具做了宽松默认兜底并返回 `ok=True`，导致 RL 策略钻空子把 `get_current_weather` 参数写成 `expression` 也能骗分；
   - **v2.1 修复**：改造为严格 JSON Schema 必填字段校验 + 错参重罚后重跑严格沙箱 Agentic RL（[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/4ke1swr3)，`reward: +0.614` / 峰值 `+2.183`），实测天气工具已精准输出 `{"name": "get_current_weather", "arguments": {"location": "杭州"}}`，复杂算式精准命中 `calculate_math`！
2. **定位并缓解从零训练 ViT 的 Feature Collapse 与模长爆炸（v2.0 → v2.1）**：
   - 诊断发现 v2.0 原生 12 层 ViT 仅用单图余弦蒸馏导致输出模长飙升至 `149~483`（文本 `embed_tokens` 仅 `1.09`）且不同图片相似度高达 `cos(城市, 熊猫) = 0.858`；
   - **v2.1 修复**：引入 **Batch-wise InfoNCE 对比蒸馏 + 模长锚定（`target_norm=1.5`）**（[Fix0](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/dmfyhb4c) → [Fix1a 视觉对齐](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/ap1s67as) → [Fix1b 联合精调](https://swanlab.cn/@fzkun/Mini-Qwen4-280M-Omni-H100/runs/101e95ou)），蒸馏阶段直接把模长钉回 `0.79~0.85`、`cos(城市, 熊猫)` 拉至 `-0.215`，终版识图已能识别「海边沙滩人像」「草地黑白动物」「室外场景」等主体（相比百亿级预训练 SigLIP 仍有数据量级差距，印证了官方 Qwen4 必须先在十亿级图文上对比预训练 ViT 再联合训的工程规律）。

---

<details>
<summary>📌 <strong>历史归档：v1 · A100-40GB 6 阶段轻量化实战（Mini-Qwen4-MoE-160M + 外挂 SigLIP + Ollama GGUF）</strong></summary>

- **硬件与模型**：单卡 `NVIDIA A100-SXM4-40GB`（`10h 23m` 零 OOM），纯文本 `Qwen4MoeForCausalLM`（`179.89M / A76.67M`）+ 外挂 `SigLIP-Base` VL。
- **核心指标**：
  - Stage 1 Pretrain（`pretrain_t2t` 500M tokens，`4h 04m`，`34.2k tok/s`）：`val_ppl: 4.77`、`0` 死专家（[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-Pretrain/runs/ar0kk4wh)）
  - Stage 2 Full SFT（`sft_t2t` 600K，`3h 50m`）：`val_ppl: 3.37`（[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-SFT/runs/3f24smf0)）
  - Stage 3 DPO（`dpo` 17.2K，`37.5m`）：`win_rate: 63.28%`（[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-DPO/runs/ssn7c3zj)）
  - Stage 4 GRPO（`rlaif` 600×4，`25.5m`）：`mean_reward: +0.6484`（[SwanLab](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-GRPO/runs/l4y64u2y)）
  - Stage 5–6 VL Align & VL SFT（`180K + 120K`，`83.4m`）：6/6 官方评测图主体精准命中（[Align](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-VL/runs/p4e7m5ol) / [SFT](https://swanlab.cn/@fzkun/Mini-Qwen4-160M-A100-VL/runs/xsfjqfpw)）
- **GGUF / Ollama**：已转换 `Q8_0` (221 MB) / `BF16` (369 MB)，A100 上实测 Ollama 推理 **`441 tok/s`**（`ollama run fzkun/mini-qwen4-moe-160m`）。

</details>

---

## ✨ 架构亮点（原汁原味保留 Qwen4-35B-A3B 核心设计）

| 架构模块 | 官方 `Qwen/Qwen4-35B-A3B` | `Mini-Qwen4-280M-Omni`（v2 主线） | `Mini-Qwen4-MoE-160M`（v1） | `Mini-Qwen4-MoE-80M` |
| :--- | :---: | :---: | :---: | :---: |
| **模型类 (`transformers>=5.27.0`)** | `Qwen4MoeForConditionalGeneration` | **`Qwen4MoeForConditionalGeneration`** | `Qwen4MoeForCausalLM` | `Qwen4MoeForCausalLM` |
| **总参数 / 文本激活参数** | `35B / A3.8B`（+ 20.5B PLE） | **`285.85M`**（Text `247.2M` / **`A98.6M`** + ViT `38.6M`） | `179.89M / A76.67M` | `79.7M / A35.7M` |
| **原生多模态视觉塔** | 27 层动态分辨率 ViT + 3D M-RoPE | **12 层动态分辨率 ViT (`512d`, `2×2` merge) + 3D M-RoPE** | 外挂 SigLIP-Base | 外挂 SigLIP-Base |
| **语言层数与混合注意力** | 40 层（3×Gated DeltaNet + 1×QSA） | **12 层（3×Gated DeltaNet + 1×QSA）× 3** | 12 层（3:1 × 3） | 8 层（3:1 × 2） |
| **隐藏维度 (`hidden_size`)** | 2048 | **768** | 640 | 512 |
| **稀疏 MoE（路由 + 共享专家）** | 256 选 8 + 共享专家 (512) | **16 选 2 (384) + 共享专家 (512)** | 16 选 2 (320) + 共享 (320) | 16 选 2 (256) + 共享 (256) |
| **GatedResidual (mHC)** | `hc_count=4, lowrank=256` | **`hc_count=4, lowrank=96`** | `hc_count=4, lowrank=80` | `hc_count=4, lowrank=64` |
| **PLE (Per-Layer N-gram)** | `ple_layer_ids=[2]` | **`ple_layer_ids=[2]`** | `ple_layer_ids=[2]` | `ple_layer_ids=[2]` |
| **词表与模板** | 248,320 | 6,400（原生含 `<vision>` / `<tool_call>` / `<think>`） | 6,400 | 6,400 |

---

## 📁 目录结构

```text
mini-qwen4/
├── configs/
│   ├── mini_qwen4_omni_280m.json         # v2 主线：285.85M 原生统一多模态 Qwen4MoeForConditionalGeneration
│   ├── mini_qwen4_moe_160m.json          # v1 轻量：179.89M-A76.67M 纯文本 MoE（适合 L4 / A100）
│   ├── mini_qwen4_moe_80m.json           # 入门级：79.7M-A35.7M（适合 T4）
│   └── README.md                         # 模型配置逐字段含义与官方 Qwen4 对照手册
├── recipes/                              # 工业级 YAML 训练配方（单阶段 + 端到端可恢复 DAG 流水线）
│   ├── pipeline_h100_280m_official_omni.yaml   # v2 H100 六阶段原生统一全模态 + Agentic RL 完整流水线（推荐）
│   ├── omni_280m_stage0_vision_distill.yaml    # Stage 0: 原生视觉塔特征蒸馏
│   ├── omni_280m_stage1_pretrain.yaml          # Stage 1: 1.50B 高质量预训练
│   ├── omni_280m_stage2_midtrain.yaml          # Stage 2: 联合多模态 Mid-Training
│   ├── omni_280m_stage3_sft.yaml               # Stage 3: 统一多模态 + Tool Use SFT
│   ├── omni_280m_stage4_grpo.yaml              # Stage 4: 可验证数学/常识 GRPO
│   ├── omni_280m_stage5_agentic_rl.yaml        # Stage 5: 真实沙箱 Multi-Turn Agentic RL
│   └── pipeline_a100_160m_minimind3_full.yaml  # v1 A100 160M 流水线
├── train.py                              # 统一工业级 CLI 入口（doctor / validate / run / pipeline）
├── tokenizer/                            # 6,400 词表（原生支持多轮对话 / <vision> / <tool_call> / <think>）
├── mini_qwen4/
│   ├── config/schema.py                  # 类型化配置 Schema + YAML 继承 + 点路径 CLI 覆盖
│   ├── engine/                           # Runtime(Single/DDP/FSDP) + 原子 Checkpoint/镜像 + Tracking + DAG Pipeline
│   ├── rl/
│   │   ├── rewards.py                    # verl 风格可插拔 RewardRegistry（含精确数学/事实校验）
│   │   └── tools_sandbox.py              # 安全 AST 工具执行沙箱（calculate_math / weather / unit / time）
│   ├── trainers/
│   │   ├── native_vl.py                  # 官方原生统一多模态训练器（vision_distill / midtrain / unified_sft）
│   │   ├── agentic_rl.py                 # 真实双轮工具环境交互 + 环境 Token Masking CISPO/GRPO 训练器
│   │   └── pretrain.py / sft.py / dpo.py / grpo.py / vl.py
│   ├── modeling.py                       # 自动适配 Qwen4MoeForConditionalGeneration 与 Qwen4MoeForCausalLM
│   └── dataset.py / native_vl_dataset.py # 打包预训练 / 混合批次原生多模态 / Tool-Use 数据流
├── ms_studio/                            # 魔搭创空间 3-Tab Gradio 永久在线应用（对话 + Function Call + 识图）
├── hf_space/                             # Hugging Face Space 3-Tab Gradio 应用模板
├── scripts/
│   ├── prepare_v2_datasets.py            # 构建 1.50B 高质量预训练 + 30.8 万清洗 SFT + 可验证 RL + VL 缓存
│   ├── prepare_v2_tool_agentic.py        # 构建多轮 Tool-Use SFT + Agentic RL 题库并同步 HF 数据集
│   ├── web_demo.py                       # Gradio 交互式对话 + 多模态识图 Web 实测台（自动支持统一模型）
│   ├── eval_stage.py / eval_chat.py / eval_vl.py
└── docs/
    ├── assets/omni_280m_training_curves.png    # H100 六阶段实测训练曲线总览
    ├── EVALUATION_GUIDE.md / QWEN4_ARCHITECTURE_GUIDE.md / architecture_visualizer.html
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/fzkun/mini-qwen4.git
cd mini-qwen4
pip install -r requirements.txt
# L4 / A100 / H100 (sm >= 80) 强烈建议安装 Triton 线性注意力与动态算子：
pip install -U "transformers>=5.27.0" flash-linear-attention kernels swanlab gradio
```

### 2. 准备 v2 高质量数据集（或直接从 Hugging Face 拉取）

```bash
# 方式 A：直接从本仓库托管的 7 子集 HF 数据集按需加载
python -c '
from datasets import load_dataset
ds = load_dataset("fzkun/mini-qwen4-omni-dataset", "sft_clean", split="train")
print(ds[0])
'

# 方式 B：一键本地重现完整 v2 预训练 + 清洗 SFT + Tool Use + Agentic RL + VL 数据
python scripts/prepare_v2_datasets.py --out_dir ./dataset_v2 --pretrain_tokens_m 2000
python scripts/prepare_v2_tool_agentic.py --out_dir ./dataset_v2
swanlab login
```

### 3. 一键启动 H100 官方 6 阶段原生统一全模态流水线

```bash
# 1. 环境自检与配方校验
python train.py doctor
python train.py validate --recipe recipes/omni_280m_stage1_pretrain.yaml

# 2. 启动 6 阶段可恢复 DAG 流水线（Stage 0 视觉蒸馏 -> Stage 1 1.50B 预训练 -> Stage 2 联合 Mid-Train -> Stage 3 统一 SFT+Tool -> Stage 4 GRPO -> Stage 5 Agentic RL）
python train.py pipeline --recipe recipes/pipeline_h100_280m_official_omni.yaml

# 3. 无改动扩展至企业多卡 FSDP
torchrun --nproc_per_node=8 train.py run --recipe recipes/omni_280m_stage1_pretrain.yaml -o dist.strategy=fsdp
```

### 4. 在线交互测试页 & 本地推理

```bash
# 启动 Gradio 交互式实测台（自动支持统一 Qwen4MoeForConditionalGeneration 单模型对话 + 识图）
python scripts/web_demo.py --model fzkun/mini-qwen4-280m-omni --share

# 或本地加载指定阶段分支（如 Tool Use 更干净的 @sft 分支）
python scripts/web_demo.py --model ./out/omni_280m_stage3_sft --share

# v1 160M 纯文本 Ollama 一键本地运行
ollama run fzkun/mini-qwen4-moe-160m
ollama run fzkun/mini-qwen4-moe-160m:bf16
```

---

## 🛠️ 不同 GPU 实测推荐参数参考

| 显卡 | 模型规格与算子 | Pretrain (`seq=512`, `bs×accum`) | SFT / Omni (`seq=768`, `bs×accum`) | 实测显存与吞吐 |
| :--- | :--- | :---: | :---: | :---: |
| **Colab T4 (16GB)** | 80M / FP16 (`init_scale=1024`) | `8 × 16` | `4 × 4` (`seq=512`) | ~10 GB |
| **Colab L4 (24GB)** | 160M / BF16 + `fla` | `16 × 8` | `8 × 4` (`seq=512`) | `11.1 GB` / `~8k tok/s` |
| **Colab A100 (40GB)** | 160M / BF16 + `fla` | `32 × 4` | `16 × 3` (`seq=768`) | `35.6 GB` / `34k tok/s` |
| **Colab H100 (80GB)** | **280M-Omni** / BF16 + `fla` | **`40 × 4`** | **`16 × 3` (`seq=768`)** | **`53.9 GB` / `61.9k tok/s` (PT)<br>`48.2 GB` / `18.1k tok/s` (Omni SFT)** |

---

## 🧰 技术栈、核心框架与企业迁移对照

| 层级 | 本项目框架 / 工具 | 企业多卡生产对应框架 |
| :--- | :--- | :--- |
| **训练与分布式** | [PyTorch](https://github.com/pytorch/pytorch) (`BF16`, `fused AdamW`, `DDP/FSDP`) | [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) / [TorchTitan](https://github.com/pytorch/torchtitan) |
| **模型与多模态底座** | [Transformers](https://github.com/huggingface/transformers) (`Qwen4MoeForConditionalGeneration`) + [FLA](https://github.com/fla-org/flash-linear-attention) + [Kernels](https://github.com/huggingface/kernels) | [ms-swift](https://github.com/modelscope/ms-swift) / [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) |
| **在线 RL / Agentic RL** | 内置 `GRPOTrainer` + `AgenticRLTrainer` + `tools_sandbox.py` | [verl](https://github.com/volcengine/verl)（Ray + vLLM/SGLang 异步多轮环境 Rollout） |
| **实验追踪与托管** | [SwanLab](https://github.com/SwanHubX/SwanLab) + [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) + [Colab CLI](https://github.com/googlecolab/google-colab-cli) | Weights & Biases / SwanLab + 企业模型仓库 |
| **推理与部署** | `scripts/web_demo.py` (Gradio) + `llama.cpp` / Ollama | [vLLM](https://github.com/vllm-project/vllm) / [SGLang](https://github.com/sgl-project/sglang) |

---

## 🙏 致谢
- 架构来源：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & Hugging Face `transformers`
- 上游开源数据来源：`wikimedia/wikipedia`、`opencsg/Fineweb-Edu-Chinese-V2.1`、`HuggingFaceFW/fineweb-edu`、`BelleGroup/train_0.5M_CN`、`Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT`、`meta-math/MetaMathQA`、`openai/gsm8k`、`NousResearch/hermes-function-calling-v1`、[jingyaogong/minimind](https://github.com/jingyaogong/minimind)
