# Partial Gated Linear Units (ParGLU)

Official Triton kernel implementation of **Partial Gating Improves Language Modeling in MoE Transformers**.

[Paper (arXiv)](https://arxiv.org/abs/2611.20663)

## Overview

ParGLU combines a gated SwiGLU branch and a non-gated squared-ReLU branch in parallel under a fixed parameter budget, improving language modeling in Mixture-of-Experts (MoE) Transformers.

## Kernel

`parglu_fused.py` provides a fused Triton implementation of ParGLU with:

- Fused forward and backward computation.
- Packed intermediate projections.
- BF16 support.
- Compatibility with standard SwiGLU.

This kernel was used in selected pretraining experiments reported in the paper.

## Requirements

- PyTorch
- Triton
- NVIDIA GPU

## Citation
```
@article{ge2026parglu,
  title={Partial Gating Improves Language Modeling in MoE Transformers},
  author={Ge, Yuting},
  journal={arXiv preprint arXiv:2611.20663},
  year={2026}
}
```

## License

Apache License 2.0.
