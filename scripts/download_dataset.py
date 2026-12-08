import argparse
import os
from huggingface_hub import hf_hub_download

REPO_ID = "jingyaogong/minimind_dataset"
DEFAULT_FILES = [
    "pretrain_t2t_mini.jsonl",
    "sft_t2t_mini.jsonl",
]


def main():
    parser = argparse.ArgumentParser(description="Download MiniMind official datasets from Hugging Face")
    parser.add_argument("--output_dir", type=str, default="./dataset")
    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_FILES,
        help="Files to download from jingyaogong/minimind_dataset",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for fname in args.files:
        dst = os.path.join(args.output_dir, fname)
        if os.path.exists(dst) and os.path.getsize(dst) > 5000:
            print(f"✅ 已存在，跳过: {dst} ({os.path.getsize(dst) / (1024**2):.2f} MB)")
            continue
        print(f"⬇️ 正在下载 {fname} ...")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=fname,
            local_dir=args.output_dir,
        )
        print(f"✅ 完成: {dst} ({os.path.getsize(dst) / (1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
