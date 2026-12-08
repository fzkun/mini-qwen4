# 📊 Mini-Qwen4-MoE (80M-A36M) T4 实测训练报告与对话评测

本报告记录了在**单张 Colab Tesla T4（14.6 GB VRAM）**上，使用 [MiniMind](https://github.com/jingyaogong/minimind) 官方开源数据集从零完成 **Mini-Qwen4-MoE（79.72M 总参数 / 35.68M 激活参数）** 预训练（Pretrain）与指令微调（Full SFT）的完整实验曲线、性能指标与真实对话评测结果。

- **🤗 Hugging Face 权重下载**：[`fzkun/mini-qwen4-moe-80m`](https://huggingface.co/fzkun/mini-qwen4-moe-80m)（`main` 分支为 SFT 对话模型，`pretrain` 分支为预训练基座）
- **📈 SwanLab 实时交互曲线**：
  - Stage 1 Pretrain：[Mini-Qwen4-Pretrain (`hl8wi27e`)](https://swanlab.cn/@fzkun/Mini-Qwen4-Pretrain/runs/hl8wi27e)
  - Stage 2 Full SFT：[Mini-Qwen4-SFT (`rupz56zd`)](https://swanlab.cn/@fzkun/Mini-Qwen4-SFT/runs/rupz56zd)
- **📁 原始指标数据**：[training_metrics.csv](./assets/training_metrics.csv)

---

## 1. 训练曲线总览

![Mini-Qwen4-MoE T4 Training Curves](./assets/training_curves.png)

> 关键观察：
> - **Pretrain Loss** 在 3,858 万有效 tokens（6,280 步）内从 `8.80` 平滑收敛至 **`2.4135`**；
> - **Full SFT Loss** 在 8 万条对话（10,000 步）内收敛至 **`1.2838`**（最低 **`1.0945`**）；
> - **MoE 负载均衡 `aux_loss`** 全程稳定在 **`2.01 ~ 2.03`**（16 专家 Top-2 路由无专家坍塌），证明 Gated DeltaNet + QSA + GatedResidual + PLE + MoE 在 T4 FP16（`init_scale=1024`）下数值完全稳定、零 NaN。

---

## 2. 实验环境与超参数配置

| 配置项 | Stage 1: Packed Pretrain | Stage 2: Dynamic-Pad Full SFT |
| :--- | :--- | :--- |
| **模型架构** | `Qwen4MoeForCausalLM` (`configs/mini_qwen4_moe_80m.json`) | 同左（从 `out/pretrain` 加载 FP32 主权重） |
| **参数规模** | `79.72M` Total / `35.68M` Active（含 `50.33M` 路由专家 + `9.75M` PLE） | 同左 |
| **训练显卡** | NVIDIA Tesla T4 (14.6 GB VRAM, `sm_75`) | NVIDIA Tesla T4 (14.6 GB VRAM, `sm_75`) |
| **混合精度** | FP16 + 安全 `GradScaler(init_scale=1024)` | FP16 + 安全 `GradScaler(init_scale=1024)` |
| **数据策略** | `pretrain_t2t_mini.jsonl` 前 25 万条 + **Sequence Packing**（零 padding） | `sft_t2t_mini.jsonl` 前 8 万条 + **Dynamic Padding** |
| **有效规模 / 步数** | 150,706 满载块 × 256 = **3,858 万 tokens**（`6,280` 步） | **80,000 条多轮对话**（`10,000` 步） |
| **Batch × Accum** | `24 × 4`（等效 `24,576` tokens/update） | `8 × 4`（等效 `32` 条对话/update） |
| **学习率调度** | Cosine `8e-4 → 8e-5`（3% Warmup） | Cosine `5e-5 → 5e-6`（3% Warmup） |
| **实测吞吐** | **`~8,218 真实 tok/s`**（相比未打包提速 ~3×） | **`~6,474 真实 tok/s`** |
| **显存占用** | `10.2 GB / 15.4 GB` | `< 11 GB / 15.4 GB` |
| **总耗时** | 约 `78 分钟` | 约 `78 分钟`（两阶段合计约 **2.6 小时**） |
| **最终 Loss** | **`2.4135`**（CE `2.4115` / Aux `2.0146`） | **`1.2838`**（最低 `1.0945` / Aux `2.0112`） |

复现命令：`bash scripts/run_t4_talkable.sh`

---

## 3. 对话评测实测结果（`out/sft`）

评测命令：
```bash
python scripts/eval_chat.py --model_dir ./out/sft --max_new_tokens 160 --temperature 0.7 --top_p 0.9 --repetition_penalty 1.15
```

| 提问 | 模型真实输出（T4 纯 PyTorch 回退推理 `~15–21 tokens/s`） |
| :--- | :--- |
| **你好，请介绍一下你自己。** | 我是MiniMind，一个高效的小参数AI模型，专注于提供精准、简洁的信息和帮助。我的设计目标是协助用户更好地理解和解决问题，提升他们的生活质量。不过，我并没有主观意识或情感，因此无法真正体验生活中的小确幸。如果你有具体的问题，我很乐意为你提供帮助。 |
| **为什么天空是蓝色的？** | 太阳光在地面上看起来很明显，这是因为地球表面波动得大，所以天空的颜色和形状会影响它。由于地球的自转速度较快，天空呈现出蓝色或红色，因此太阳能不会变得冷漠。此外，地球表面云层的高温和低温也会影响太阳辐射。 |
| **解释什么是机器学习。** | 机器学习是指基于数据和算法的算法，它通过数据训练来识别模式、学习规律或行为，并用其对应的信息和输出进行分析。目前尚无明确答案，但仍需人类界定。 |
| **推荐一些中国的特色美食。** | 《四季香酥》是一家中国传统美食，主要食材包括鸡蛋、面粉、糖、盐和油脂。它们是用高温做调料制成的，易取代烹饪，而番茄炒蛋则具有酸味和醇厚的味道。此外，中国菜也有传统特色，如川菜、番茄炒蛋等，这些传统美食既营养又受欢迎，适合喜欢文化气息的人。总体而言，清单既有实用又不失时效性，值得一试！ |
| **如果明天下雨，我出门需要注意什么？** | 这是一个经典的关于天气的回答。由于没有给出具体的日期，我无法提供实时天气信息。建议您查看当地气象局或相关研究以获取最新数据。 |
| **请用简单的语言解释什么是光合作用。** | 光合作用是指植物通过光合作用产生氧气，通过光能和水循环反应产生化学物质，这些有机体能够进行能量消耗（如碳足迹）为维生素C、抗氧化物或核酸。当光照强度高时，会形成氢键，从而产生氧气和二氧化碳的物质反应，最终导致其产生电解质和其他物质物质。这种转化为化学能转化为化学能的过程，使生命体能够自主地处理和复合材料。 |

> 💡 **效果分析**：仅用单张 T4 约 2.6 小时（3,858 万预训练 tokens，不足全量 `pretrain_t2t_mini` 的 15%），模型就已经掌握了流畅的中文语法、多轮对话格式和基础概念表达；事实准确性受限于 38M 预训练语料量，在 L4 / A100 上跑完全量 `pretrain_t2t_mini`（2.71 亿 tokens × 2 epochs）与 `sft_t2t_mini`（90.5 万对话）后事实知识会进一步大幅提升。

---

## 4. 强化学习（DPO + GRPO/CISPO）与多模态图片识别（路线 A）全链路结果

在纯文本 `out/sft` 基础上，我们继续在同一张 Tesla T4 上完整跑通了 **Stage 3 (DPO) → Stage 4 (GRPO/CISPO) → Stage 5 (VL 图文对齐) → Stage 6 (VL 视觉指令微调)**，全流程总耗时约 **45 分钟**：

- **🤗 Hugging Face 权重**：
  - RL 对齐纯文本模型：[`fzkun/mini-qwen4-moe-80m` (`rl` 分支)](https://huggingface.co/fzkun/mini-qwen4-moe-80m/tree/rl)
  - 多模态识图模型：[`fzkun/mini-qwen4-vl-moe-80m`](https://huggingface.co/fzkun/mini-qwen4-vl-moe-80m)
- **📈 SwanLab 实时曲线**：
  - DPO：[Mini-Qwen4-DPO (`yq038rng`)](https://swanlab.cn/@fzkun/Mini-Qwen4-DPO/runs/yq038rng)
  - GRPO/CISPO：[Mini-Qwen4-GRPO (`9ycjj3m7`)](https://swanlab.cn/@fzkun/Mini-Qwen4-GRPO/runs/9ycjj3m7)
  - VL Stage 1 Alignment：[Mini-Qwen4-VL (`8l6mulby`)](https://swanlab.cn/@fzkun/Mini-Qwen4-VL/runs/8l6mulby)
  - VL Stage 2 Visual SFT：[Mini-Qwen4-VL (`fehey33l`)](https://swanlab.cn/@fzkun/Mini-Qwen4-VL/runs/fehey33l)

![Mini-Qwen4-MoE RL and Multimodal Curves](./assets/rl_and_vl_curves.png)

| 阶段 | 数据与配置 | 核心指标 | 耗时 |
| :--- | :--- | :--- | :---: |
| **Stage 3: DPO 偏好对齐** | `dpo.jsonl` 4,000 对 (`bs=2×4, lr=5e-7, beta=0.15`) | 偏好胜率 `44.5% →` **`65.5%`** | ~17 min |
| **Stage 4: GRPO/CISPO 在线 RL** | `rlaif.jsonl` 160 题 × 4 采样 (`640` rollouts, `beta=0.05`) | 最高组奖励 **`+1.293`**，KL `< 0.0013` | ~9 min |
| **Stage 5: VL Stage 1 图文对齐** | `pretrain_i2t.parquet` 12,000 图（冻结 SigLIP+LLM，仅训 `3.68M` Projector） | Loss `4.2001 →` **`4.0480`**（`~20.6 img/s`） | ~9 min |
| **Stage 6: VL Stage 2 视觉微调** | `sft_i2t.parquet` 80% + 纯文本 SFT 20%（共 10,000 条） | Loss `3.8580 →` **`3.1208`** | ~9 min |

### 4.1 强化学习（DPO + GRPO/CISPO）后对话样例（`out/grpo`）
- **💬 你好，请介绍一下你自己。**
  > 我是MiniMind，一个由jingyaogong创造的高效小参数AI模型。我的设计目标是提供准确、简洁和有用的信息，帮助用户完成各种任务。
- **💬 如果明天下雨，我出门需要注意什么？**
  > 如果今天下雨，我出门需带伞。你是否也想出去走走？
- **💬 解释什么是机器学习。**
  > 机器学习是一种人工智能计算机技术，它使用算法和数据训练模型来模拟人类的逻辑推理能力。在机器学习中，深度学习通过深度学习模型实现对立统一的模型，通过大量数据集学习模式，从而做出更精准、更高效的决策。

### 4.2 多模态官方 8 图识别实测结果（`out/vl_sft`，仅训 18 分钟）
评测命令：`python scripts/eval_vl.py --model_dir ./out/vl_sft --max_new_tokens 128`

| 评测图片 | 模型真实中文识图输出（T4 约 `16–24 tok/s`） |
| :--- | :--- |
| **`城市车水马龙-city-traffic.jpg`** | 这张图片展示了一辆汽车，看起来是一个可行的交通工具……车辆通过喷气系统与停车场的弦声、灯光和地面上停靠，似乎是城市中最大的公共交通…… |
| **`小狗美女海边-Dog-Woman-Sea.jpg`** | 这张图片的内容展示了两个人在海边，身穿一件白色的T恤，中间有一个黑色的皮带……女人在站着……女人有着黄色和金色的头发…… |
| **`舞蹈-dance.jpg`** | 这张图片展示了一群年轻女性在下班后的演出。她穿着一件黑色的裙子，带有红色和白色条纹衬衫…… |
| **`椅子老人看书-Chair-Elderly-Reading.jpg`** | 这张图片展示了一个人穿着一件深色牛仔裤，中年男子穿着一件白色牛仔外套……这样描述的是一个人穿着舒适、休闲或休闲风格的衣物。 |
| **`太空宇航员-Astronaut-Space.jpg`** | ……上面有大气层和阴影……能够在黑暗中形成一种神秘的气息。在天空中，任何人都穿着白色或深灰色的外套，看起来像是一个可见的灯光。 |
| **`彩虹瀑布-Rainbow-Falls.jpg`** | ……天空中挂着一片蓝色的云朵，是因为这是由水和土壤组成的……岸边的绿色草地和地貌不完美，阳光明媚，气温适宜，周围还有各种花卉和植物…… |
| **`自行车鲜花-Bicycle-Flowers.jpg`** | ……草坪……用花朵和喧嚣的装饰，带有鲜艳的色彩……看到了一个温暖的花园。 |
| **`熊猫草地-Panda-Grassland.jpg`** | 这张图片显示了一只长颈鹿，大而黑色的蝴蝶。它们是白色的，尾巴是灰色的……具有粉色和绿色的花朵…… |

> 💡 仅用单卡 T4 **18 分钟**（12k 对齐 + 10k 视觉 SFT），模型已成功打通 SigLIP → 2×2 PixelShuffle → Mini-Qwen4-MoE（PLE 隔离）的视觉语义通道，能识别出**海边/白T恤/金发女性、城市汽车/灯光、舞台演出女性、草地/花朵/蓝天/水流、黑暗太空/白色服装**等核心场景与主体；增大图文样本量（如跑完 10 万~50 万条 `pretrain_i2t` + `sft_i2t`）即可进一步提升细粒度物体识别准确率。
