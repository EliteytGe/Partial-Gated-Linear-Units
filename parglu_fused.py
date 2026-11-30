"""Opt-in packed ParGLU activation for the scaling model."""
from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.nn import functional as F


@triton.jit
def _activation(U, A, DY, DU, width_s, width_r, tiles, BACK: tl.constexpr,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // tiles
    col = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    w = width_s + width_r
    src = row * (w + width_s)
    dst = row * w + col
    gate = col < width_s
    valid = col < w
    dtype = U.dtype.element_ty
    # Both branches read their value at the same offset in the packed projection.
    value = tl.load(U + src + width_s + col, valid, 0).to(tl.float32)
    g = tl.load(U + src + col, gate, 0).to(tl.float32)
    e = libdevice.exp(-g)
    sig = tl.div_rn(1., 1. + e)
    silu = tl.div_rn(g, 1. + e).to(dtype).to(tl.float32)
    pos = tl.where(value <= 0, 0., value)
    if BACK:
        dy = tl.load(DY + dst, valid, 0).to(tl.float32)
        dy_gate = dy.to(dtype).to(tl.float32)
        ds = (dy_gate * value).to(dtype).to(tl.float32)

        # PyTorch evaluates (dy * sig) before multiplying by the last factor.
        dg = (ds * sig) * (1. + g * (1. - sig))
        dv = tl.where(gate, dy_gate * silu, tl.where(value <= 0, 0., dy * (2. * pos).to(dtype).to(tl.float32)))
        tl.store(DU + src + col, dg, gate)
        tl.store(DU + src + width_s + col, dv, valid)
    else:
        tl.store(A + dst, tl.where(gate, (silu * value).to(dtype).to(tl.float32), pos * pos), valid)


class _Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, s, r, out_dtype):
        a = u.new_empty((*u.shape[:-1], s + r), dtype=out_dtype)
        ctx.save_for_backward(u)
        ctx.widths = s, r
        _launch(u, a, a, u, s, r, False)
        return a

    @staticmethod
    def backward(ctx, dy):
        u, = ctx.saved_tensors
        s, r = ctx.widths
        du = torch.empty_like(u)
        _launch(u, dy, dy.contiguous(), du, s, r, True)
        return du, None, None, None


def _launch(u, a, dy, du, s, r, backward):
    tiles = triton.cdiv(s + r, 256)
    rows = u.numel() // u.shape[-1]
    with torch.cuda.device(u.device):
        _activation[(rows * tiles,)](u, a, dy, du, s, r, tiles, backward, 256,
                                     enable_fp_fusion=False)


def packed_activation(u, s, r, *, project_bf16=False):
    if s < 0 or r < 0 or u.shape[-1] != 2 * s + r:
        raise ValueError("invalid packed projection widths")
    if (u.is_cuda and u.dtype == torch.bfloat16 and u.is_contiguous()
            and u.numel() and s + r
            and (u.numel() // u.shape[-1]) * triton.cdiv(s + r, 256) < 2**31):
        autocast = torch.is_autocast_enabled('cuda')
        folded_cast = project_bf16 and torch.get_autocast_dtype('cuda') == torch.bfloat16
        promoted = autocast and not folded_cast
        return _Packed.apply(u, s, r, torch.float32 if promoted else u.dtype)
    g, v, rv = u.split((s, s, r), dim=-1)
    return torch.cat((F.silu(g) * v, F.relu(rv).square()), dim=-1)


@contextmanager
def fused_experts(model_module):
    """Enable fusion in an isolated benchmark or training process."""
    original = getattr(model_module, '_expert_activation', None)
    original_dense = model_module.ParGLU.forward

    def dense_forward(layer, x):
        s, _, r = layer.widths
        a = packed_activation(layer.up(x), s, r, project_bf16=True)
        return layer.down(a)

    def activate(u, cfg):
        if cfg.variant == "parglu":
            return packed_activation(u, cfg.s, cfg.r, project_bf16=True)
        return original(u, cfg)

    if original is not None:
        model_module._expert_activation = activate
    model_module.ParGLU.forward = dense_forward
    try:
        yield
    finally:
        model_module.ParGLU.forward = original_dense
        if original is not None:
            model_module._expert_activation = original
