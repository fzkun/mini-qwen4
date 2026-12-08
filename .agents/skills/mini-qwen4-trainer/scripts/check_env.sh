#!/usr/bin/env bash
set -euo pipefail

python3 - << 'EOF'
import os, shutil, sys, torch

print("=== Mini-Qwen4-MoE Environment Check ===")
print(f"Python       : {sys.version.split()[0]}")
print(f"PyTorch      : {torch.__version__} | CUDA: {torch.cuda.is_available()}")

try:
    import transformers
    has_qwen4 = hasattr(transformers, "Qwen4MoeForCausalLM")
    print(f"Transformers : {transformers.__version__} | Qwen4MoeForCausalLM: {has_qwen4}")
    if not has_qwen4:
        print("❌ Need transformers >= 5.27.0: pip install -U 'transformers>=5.27.0'")
except ImportError:
    print("❌ transformers not installed")

if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    print(f"GPU          : {name} | sm_{cc[0]}{cc[1]} | VRAM: {vram_gb:.1f} GB | Native BF16: {bf16}")
    if cc[0] < 8:
        print("Profile      : T4 / Turing -> FP16 (init_scale=1024), use_kernels=False, Pretrain bs=8x16, SFT bs=4x4")
    elif vram_gb < 32:
        print("Profile      : L4 / 24GB -> BF16, use_kernels=True, Pretrain bs=16x8, SFT bs=8x2, num_workers=4")
    else:
        print("Profile      : A100/H100 -> BF16 + use_compile=1, use_kernels=True, Pretrain bs=32x4, SFT bs=16x1, num_workers=8")
else:
    print("⚠️ No CUDA GPU detected.")

total, used, free = shutil.disk_usage(".")
print(f"CPU / Disk   : {os.cpu_count()} cores | Free disk: {free / (1024 ** 3):.1f} GB")

netrc = os.path.expanduser("~/.swanlab/.netrc")
has_env = bool(os.environ.get("SWANLAB_API_KEY", "").strip())
print(f"SwanLab Auth : netrc={os.path.exists(netrc)} | env={has_env}")
EOF
