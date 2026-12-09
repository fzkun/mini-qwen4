# 📏 Mini-Qwen4-MoE 分阶段评测方法与效果判断指南

本文档系统整理了 **Pretrain → Full SFT → DPO → GRPO/CISPO → VL Stage 1 (Align) → VL Stage 2 (Visual SFT)** 全部 6 个阶段的**标准化评测命令、核心定量指标、效果判断阈值（PASS / WARN / FAIL）以及异常排障方法**。

仓库配套了一键评测脚本 [scripts/eval_stage.py](../scripts/eval_stage.py)，可直接输出结构化 JSON 指标、真实生成样例与自动工程诊断结论。

---

## 一、总览：6 阶段核心指标与判定标准

| 阶段 | 核心关注点 | 关键定量指标 | 🟢 良好 / 通过标准 | 🟡 警示 / 待调优 | 🔴 异常 / 翻车信号 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Pretrain** | 语言建模、常识基础、MoE 均衡 | `val_loss` / `val_ppl` / `BPB` / `aux_loss` / `moe_dead_experts` / `ppl@128→512` | `val_ppl < 15`、`aux ≈ 2.00~2.03`、`死专家 = 0`、长序列 PPL 递减、`distinct_4 >= 0.65` | `val_ppl 15~30`（语料量不足）或续写偶有重复 | `val_ppl > 30`、`NaN`、`aux_loss > 2.5`、大量死专家、输出乱码 |
| **2. Full SFT** | 指令遵循、对话格式、不复读 | Assistant `val_ppl`、`eos_rate`、`distinct_4` | `val_ppl < 5.0`（`loss < 1.6`）、`eos_rate >= 70%`、`distinct_4 >= 0.78`、直接答问题而非续写题干 | `val_ppl 5.0~8.0` 或偶尔截断/答非所问 | 仍把问题当题干续写、胡言乱语、`eos_rate < 30%`（无限灌水） |
| **3. DPO** | 人类偏好对齐、抑止低质回答 | Held-out `win_rate`、`reward_margin` | `win_rate >= 60%`、`mean_margin > +0.05`、回答更简洁有条理 | `win_rate 50%~60%`（`beta` 或学习率偏保守） | `win_rate < 50%`、回答变极短/模板化（`lr` 太大破坏语言能力） |
| **4. GRPO / CISPO** | 在线强化、反复读、格式与可验证推理 | `mean_reward`、`kl_div`、`policy_entropy`、`clip_fraction`、`distinct_4` | `mean_reward` 稳步上升、`kl < 0.05`、`policy_entropy` 温和下降不归零、`distinct_4 >= 0.80` | 奖励震荡或响应长度剧烈拉长/缩短 | **熵坍塌**（所有问题输出同一句套话）、`kl` 飙升（>0.5）、Reward Hacking |
| **5. VL Stage 1 (Align)** | 视觉空间投影打通（冻结 SigLIP+LLM） | `loss` 下降趋势、粗粒度场景描述 | `loss` 从 `~4.5+` 平滑降至 `~3.0~3.8`、能描述主场景/颜色/人物衣着 | `loss` 停滞（数据量 <20k 或 Projector LR 偏小） | 无论换什么图都输出一模一样的回答（视觉特征未注入或 PLE 未隔离） |
| **6. VL Stage 2 (SFT)** | 细粒度物体识别 + 纯文本防遗忘 | 8 图 `visual_concept_hit_rate`、`caption_distinct_4`、`text_retention_distinct_4` | 视觉关键词命中率 **`>= 65%`**（准确认出熊猫/自行车/彩虹/海边等核心主体）且纯文本问答不退化 | 命中率 `35%~65%`（大场景对但细粒度物体易幻觉，如熊猫认成长颈鹿） | 命中率 `< 25%`、严重幻觉，或纯文本问答退化成乱码/复读（需提高 `text_mix_ratio`） |

---

## 二、逐阶段评测实操方法

### Stage 1：Pretrain（预训练基座）
**不要用对话模板测基座**！基座还没学过对话轮次，应该测 **验证集困惑度（PPL / BPB）+ 续写质量 + MoE 路由健康度 + 长上下文衰减**。

```bash
python scripts/eval_stage.py \
  --stage pretrain \
  --model_dir ./out/pretrain_160m \
  --data_path ./dataset/pretrain_t2t_mini.jsonl \
  --num_eval_samples 128 \
  --output_json ./out/pretrain_160m/eval_report.json
```
- **如何判断好不好**：
  1. **看 `val_ppl` 与 `bpb`**：同样 6,400 词表下，80M 跑 38M tokens 约 `loss ≈ 2.41`；160M 跑 80M tokens 独立验证集 `val_ppl` 应进入 `10~12`（`val_loss ≈ 2.3~2.45`）。跨不同词表模型对比时看 **`bpb`（越低越好）**。
  2. **看 `context_decay`（`ppl@128 → ppl@256 → ppl@512`）**：正常情况下上下文越长 PPL 越低，说明 **Gated DeltaNet + QSA** 真正利用了前文信息。
  3. **看 `moe_dead_experts` 与 `moe_load_max_over_mean`**：`死专家 = 0` 且最大负载/平均负载 `< 2.5` 说明 16 个路由专家工作均衡。
  4. **看续写样例**：给「机器学习是一种」「Python 是一种」能自然展开、逻辑连贯、不乱码即可；如果把「水的沸点是」续写成一道习题（而不是回答 100℃），这在 Pretrain 阶段属于**完全正常**。

---

### Stage 2：Full SFT（指令微调）
SFT 的核心任务是把「续写机器」变成「听懂指令并知道何时停止的对话助手」。

```bash
python scripts/eval_stage.py \
  --stage sft \
  --model_dir ./out/sft_160m \
  --data_path ./dataset/sft_t2t_mini.jsonl \
  --num_eval_samples 128 \
  --output_json ./out/sft_160m/eval_report.json
```
- **如何判断好不好**：
  1. **核心转变验收**：再问「水在标准大气压下的沸点是多少摄氏度？」时，必须**直接给出答案**，而不再续写题干。
  2. **看 `eos_rate`（正常收尾率）**：`>= 70%` 表示模型学会了说完就停，不会一直写到 `max_new_tokens` 强行截断。
  3. **看 `distinct_4`**：`>= 0.78` 表示无明显车轱辘复读。
  4. **对比 Stage 1**：也可运行 `python scripts/eval_chat.py --model_dir ./out/sft_160m --interactive` 手动多轮追问，测试上下文连贯性。

---

### Stage 3：DPO（离线偏好对齐）
DPO 在不显著破坏语言能力的前提下，让模型对 `chosen`（优质回答）的概率相对 `rejected`（劣质回答）持续抬高。

```bash
python scripts/eval_stage.py \
  --stage dpo \
  --model_dir ./out/dpo_160m \
  --ref_dir ./out/sft_160m \
  --data_path ./dataset/dpo.jsonl \
  --num_eval_samples 128 \
  --output_json ./out/dpo_160m/eval_report.json
```
- **如何判断好不好**：
  1. **偏好胜率 `win_rate`**：相对未对齐基线（约 45%~50%）应明显跃升至 **`>= 60%`**。
  2. **平均间隔 `mean_margin`**：稳定为正且不至于爆炸（若 `margin > 5` 往往伴随语言能力退化）。
  3. **防退化复测**：顺手跑一遍 `eval_chat.py --model_dir ./out/dpo_160m`，确认没有因为 `lr` 过大导致回答变短或胡言乱语（DPO 学习率通常为 SFT 的 `1/20 ~ 1/50`，如 `5e-7`）。

---

### Stage 4：GRPO / CISPO（在线强化学习）
在线 RL 最怕两件事：**Reward Hacking（钻打分空子）** 和 **Entropy Collapse（策略熵归零、千篇一律）**。

```bash
python scripts/eval_stage.py \
  --stage grpo \
  --model_dir ./out/grpo_160m \
  --data_path ./dataset/rlaif.jsonl \
  --num_eval_samples 24 \
  --output_json ./out/grpo_160m/eval_report.json
```
- **如何判断好不好**：
  1. **对照 SwanLab 曲线**：观察 `reward` 上升、`kl_div` 受控（`< 0.05`）、`policy_entropy` 温和下降但不塌陷到接近 `0`、`clip_fraction` 不长期高于 `30%`。
  2. **看分项 `reward_breakdown`**：重点看 `reward/anti_repetition`（复读惩罚是否趋近 `0`）和 `reward/eos_completion`（是否稳定收尾）。
  3. **抽查 `sample_outputs`**：如果奖励很高但所有回答都长成同一种模板，说明触发了 Reward Hacking，需调大 `beta`（KL 惩罚）或扩充 Reward 维度。

---

### Stage 5 & 6：VL 多模态（图文对齐 & 视觉指令微调）
多模态验收必须**同时看两点**：**看得准不准（视觉理解）** + **有没有变傻（纯文本防遗忘）**。

```bash
python scripts/eval_stage.py \
  --stage vl \
  --model_dir ./out/vl_160m_sft \
  --image_dir ./eval_images/dataset/eval_images \
  --output_json ./out/vl_160m_sft/eval_report.json
```
- **如何判断好不好**：
  1. **视觉通道是否真打通（盲测检验）**：比较 8 张不同图片的描述——如果换图后描述完全随图变化（海边/城市/太空/草地/舞台），说明 SigLIP → PixelShuffle → LLM 通道健康；如果换图后输出高度雷同，说明视觉 token 被忽略或 `ple_input_ids` 未做好图像占位隔离。
  2. **细粒度命中率 `visual_concept_hit_rate`**：
     - 仅训 1–2 万图文样本：通常能对大场景/颜色（命中率 ~40%–55%），细粒度物体容易幻觉（如把熊猫认成长颈鹿）。
     - 扩充至 **10 万对齐 + 8 万视觉 SFT**：细粒度主体（熊猫、自行车、彩虹/瀑布、宇航员、汽车）命中率应显著跃升至 **`>= 65%`**。
  3. **纯文本防遗忘 `text_retention_samples`**：脚本会自动在**不传图（`pixel_values=None`）**的情况下跑 3 道纯文本对话题，确认模型没有因为视觉微调丢失原有中文对话能力（若退化明显，调低 `vl.llm_lr` 或将 `vl.text_mix_ratio` 提升到 `0.2~0.3`）。

---

## 三、进阶：对接企业级自动化评测框架

当你将本仓库的模型或更大规模模型接入生产评测流水线时，导出目录（`./out/pretrain_160m`、`./out/sft_160m`、`./out/grpo_160m`）是**原生标准 Hugging Face 格式**，可直接无缝接入以下工业标准评测框架：

| 评测场景 | 企业主流框架 | GitHub 地址 | 常用基准数据集 |
| :--- | :--- | :--- | :--- |
| **基座 & 纯文本对话** | **lm-evaluation-harness** | [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | HellaSwag、PIQA、ARC、MMLU、GSM8K |
| **中文综合 & 推理** | **OpenCompass** / **EvalScope** | [open-compass/opencompass](https://github.com/open-compass/opencompass) / [modelscope/evalscope](https://github.com/modelscope/evalscope) | C-Eval、CMMLU、C3、CLUE、IFEval |
| **多模态 VLM 综合** | **VLMEvalKit** | [open-compass/VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | MMBench、MMMU、DocVQA、OCRBench、HallusionBench |
