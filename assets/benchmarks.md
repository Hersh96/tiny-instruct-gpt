## Benchmarks: preset `small` on NVIDIA GeForce RTX 4050 Laptop GPU

### Training throughput

| setup | tokens/sec | speedup |
|---|---:|---:|
| fp32, eager | 34,100 | 1.00x |
| bf16 autocast, eager | 73,158 | 2.15x |
| bf16 autocast + torch.compile | n/a (failed on this platform) | - |

### Generation speed (batch 1, 256 new tokens)

| setup | tokens/sec | speedup |
|---|---:|---:|
| no KV-cache (recompute full context) | 64 | 1.00x |
| KV-cache | 72 | 1.12x |
