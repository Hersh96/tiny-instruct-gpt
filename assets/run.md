# Training run: Windows laptop, RTX 4050

## Hardware and software

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB (Ada; bf16 autocast used by default)
- OS: Windows 11 Home
- Python 3.13.14, torch 2.11.0+cu128 (no triton, so `torch.compile` is unavailable; every run used `--no-compile`)

## Commands

```bash
python scripts/prepare.py --pretrain_mb 600 --sft_mb 150 --vocab_size 8192
python train.py --stage pretrain --preset small --max_iters 5000 --no-compile
python train.py --stage sft --init_from out/pretrain/ckpt.pt --max_iters 1500 --no-compile
python scripts/plot.py out/pretrain/log.csv out/sft/log.csv --out assets/loss.png
python bench.py --preset small
python sample.py --ckpt out/sft/ckpt.pt --chat "<prompt>"          # see samples.md
python sample.py --ckpt out/pretrain/ckpt.pt --prompt "Once upon a time, there was a"
```

Data: 131,363 SFT train / 23,851 SFT val chat examples; model is 12.59M params (9.44M non-embedding),
6 layers, 6 heads (2 KV heads), d=384, context 512, vocab 8192.

## Wall-clock

| stage | iters | tokens/iter | compute time | notes |
|---|---:|---:|---:|---|
| pretrain | 5000 | 65,536 | ~1 h 48 min | ~53k tok/s steady state. The logged elapsed was 61,758 s because the laptop slept three times mid-run (gaps of ~49 min, ~8 min and ~14.4 h); those gaps are excluded here. |
| SFT | 1500 | ≤65,536 | 34.5 min (2,069 s) | throughput varied 15k–58k tok/s (laptop GPU shared with the desktop, thermals) |

## Final losses

| stage | final train | final val | best val (checkpoint kept) |
|---|---:|---:|---:|
| pretrain | 1.2733 | 1.3141 | 1.3141 (iter 5000) |
| SFT | 1.0046 | 1.0467 | 1.0349 (iter 1000) |

`out/sft/ckpt.pt` is the best-val checkpoint (iter 1000), which is what the samples and the Space use.

## Ablations

`EXTRA=--no-compile ITERS=1500 bash scripts/ablate.sh` (Git Bash, venv python on PATH). About 22-31 min per variant.
The PC went offline during the +rope run, so that run was restarted from scratch; the finished gpt2 and +rmsnorm runs were kept.
Results: [ablations.md](ablations.md), [ablations.png](ablations.png).

## Code changes for Windows

- `bench.py`: the training benchmark catches a failing variant and records it as `n/a` instead of crashing.
  `torch.compile` fails with `TritonMissing` because triton isn't installed on this Windows setup.
- `scripts/ablate.sh`: new `EXTRA` env var appended to every train command, so it can be run as
  `EXTRA=--no-compile ITERS=1500 bash scripts/ablate.sh`.
- `scripts/make_space.py`: write README.md and requirements.txt with `encoding="utf-8"` (the README has an emoji and Windows defaults to cp1252, which crashed the bundler).

No other changes were needed; `pytest -q` passed (12 tests).
