---
title: DwightGPT
emoji: 🥕
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: A tiny GPT trained from scratch that writes kids' stories
---

# DwightGPT

A 12.6M-parameter GPT written and trained from scratch (own BPE tokenizer, RoPE, RMSNorm, SwiGLU, GQA,
KV-cache), pretrained on TinyStories and instruction-tuned to write children's stories on request.

This Space is static: the model runs in your browser in plain JavaScript (`dwight.js`), from fp16 weights
exported from the PyTorch checkpoints (`models/sft.bin` is the instruct model, `models/pretrain.bin` the base model).

Code, training details and results: https://github.com/Hersh96/tiny-instruct-gpt
