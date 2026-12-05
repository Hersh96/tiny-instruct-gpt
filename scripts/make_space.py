"""Bundle the trained model and demo into a Hugging Face Space, and optionally upload it.

  python scripts/make_space.py                              # writes space/ only
  HF_TOKEN=hf_... python scripts/make_space.py --repo <user>/dwightgpt   # writes and uploads

The Space runs app.py on the free CPU tier. Checkpoints are saved as fp16 to halve the download;
app.py loads them back as fp32.
"""

from __future__ import annotations

import argparse
import os
import shutil

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPACE_README = """---
title: DwightGPT
emoji: 🥕
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
license: mit
short_description: A tiny GPT trained from scratch that writes kids' stories
---

# DwightGPT

A {params:.1f}M-parameter GPT written and trained from scratch (own BPE tokenizer, RoPE, RMSNorm, SwiGLU, GQA,
KV-cache), pretrained on TinyStories and instruction-tuned to write children's stories on request.

Code, training details and results: {code_url}
"""

SPACE_REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
numpy
"""


def shrink(src: str, dst: str) -> int:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    model = {k: (v.half() if v.is_floating_point() else v) for k, v in ckpt["model"].items()}
    keep = {k: ckpt[k] for k in ("config", "iter", "val_loss", "stage") if k in ckpt}
    torch.save({"model": model, **keep}, dst)
    return sum(v.numel() for v in model.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "space"))
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "out/sft/ckpt.pt"))
    ap.add_argument("--base_ckpt", default=os.path.join(ROOT, "out/pretrain/ckpt.pt"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "data/tokenizer.json"))
    ap.add_argument("--code_url", default="https://github.com/Hersh96/tiny-instruct-gpt")
    ap.add_argument("--gradio_version", default="5.49.1")
    ap.add_argument("--repo", default=None, help="Space id like user/dwightgpt; uploads when set")
    args = ap.parse_args()

    out = args.out
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "out/sft"))
    os.makedirs(os.path.join(out, "data"))
    shutil.copy(os.path.join(ROOT, "app.py"), out)
    shutil.copytree(os.path.join(ROOT, "tinygpt"), os.path.join(out, "tinygpt"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(args.tokenizer, os.path.join(out, "data/tokenizer.json"))
    n = shrink(args.ckpt, os.path.join(out, "out/sft/ckpt.pt"))
    if os.path.exists(args.base_ckpt):
        os.makedirs(os.path.join(out, "out/pretrain"))
        shrink(args.base_ckpt, os.path.join(out, "out/pretrain/ckpt.pt"))
    with open(os.path.join(out, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(SPACE_REQUIREMENTS)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(SPACE_README.format(params=n / 1e6, code_url=args.code_url, gradio_version=args.gradio_version))
    print(f"wrote {out}")

    if args.repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(args.repo, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=args.repo, repo_type="space",
                          commit_message="Deploy DwightGPT demo")
        print(f"live at https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()
