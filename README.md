# specdecode-bench

Reproducible, zero-dependency Python 3.11 empirical benchmark of **DraftPort** ([arXiv:2612.39087v1](https://arxiv.org/abs/2612.39087v1)) — *Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding* (Hou & Kwok, Dec 2026).

## Empirical Results (`hidden_dim=24`, `vocab_size=32`, `block_size=8`, 6 seeds, `sha256=ac40d43058d6eadd...`)

| Calib Set $N$ | Method | Mean $\alpha$ | $E[\text{tokens/step}]$ | Speedup ($c=10$) |
|---:|---|---:|---:|---:|
| 32 | `unaligned_direct` | 0.0822 | 1.09 | 0.60x |
| 32 | `draftport_affine` | **0.8731** | **5.56** | **3.09x** |
| 128 | `unaligned_direct` | 0.0753 | 1.08 | 0.60x |
| 128 | `draftport_affine` | **0.9714** | **8.04** | **4.46x** |
| 512 | `draftport_affine` | **0.9849** | **8.48** | **4.71x** |

## Reproduce Locally

```bash
python3 -m unittest discover -s tests -v
python3 -m specdecode_bench.runner --out results/draftport_results.json --seeds 6
```

## License

MIT
