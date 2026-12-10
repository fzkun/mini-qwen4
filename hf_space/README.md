---
title: Mini-Qwen4-280M-Omni
emoji: 🚀
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
python_version: 3.12
app_file: app.py
pinned: false
models:
  - fzkun/mini-qwen4-280m-omni
datasets:
  - fzkun/mini-qwen4-omni-dataset
---

# 🚀 Mini-Qwen4-280M-Omni 在线体验台

基于官方 **Qwen4** 原生统一多模态架构（`Qwen4MoeForConditionalGeneration`）等比例缩放训练的轻量级全模态模型（总参 `285.85M` = 语言主干 `247.23M` / 激活 `98.60M` + 原生 12 层动态分辨率 ViT `38.61M`）。

一套权重同时支持：
- 💬 **纯文本中英流式对话**
- 🛠️ **多轮 Tool Use 函数调用（内置真实 AST 沙箱实时执行闭环）**
- 🖼️ **原生多模态图像理解**

- 代码仓库：https://github.com/fzkun/mini-qwen4
- 模型权重：https://huggingface.co/fzkun/mini-qwen4-280m-omni
- 训练数据集：https://huggingface.co/datasets/fzkun/mini-qwen4-omni-dataset
