"""MAGI-2 SwiGLU-535 (`swiglu_53_convrot` + `lm5_bp_convrot`) codec & fused Triton kernels.

Format summary (ConvRot-256 rotated basis, zero group scales, universal Gaussian Lloyd-Max LUTs):
  - `swiglu_53_convrot` (for MoE W_gate_up [E, 2*F, K]):
      * `weight`:       uint8 [E, F, K]   -> bits[4:0] = 5-bit LM5 gate, bits[7:5] = 3-bit LM3 up
      * `weight_scale`: fp32  [E, 2*F]    -> [:F] gate row scales, [F:] up row scales
      * `weight_lut5`:  int8  [32]        -> universal symmetric Gaussian LM5 codebook in [-127, 127]
      * `weight_lut3`:  int8  [8]         -> universal symmetric Gaussian LM3 codebook in [-127, 127]
  - `lm5_bp_convrot` (for MoE W_down [E, N, K]):
      * `weight`:       uint8 [E, N, K//2] -> 4-bit low plane (2 nibbles/byte, even col in low nibble)
      * `weight_hi`:    uint8 [E, N, K//8] -> 1-bit high plane (8 bits/byte, bit j = col % 8)
      * `weight_scale`: fp32  [E, N]       -> per-row scales
      * `weight_lut5`:  int8  [32]         -> universal symmetric Gaussian LM5 codebook in [-127, 127]

Execution modes (selected automatically by tokens/expert or forced via `MAGI2_SWIGLU535_MODE`):
  - `fused` (default in `auto` mode across all regimes up to `FUSED_M_THRESHOLD=1_000_000`):
      1. `_fused_swiglu53_w8a8_grouped_kernel`: reads X_i8 once & W_gate_up once at 0.5 B/param,
         decodes gate(5b) + up(3b, register LUT3) in registers, runs INT8 Tensor Core MMA (BM=32/64/128),
         applies exact clamped SwiGLU7 in FP32 epilogue -> writes [M, F] BF16 (ZERO W_i8 scratch, ZERO [M, 2*F] buffer!).
         Takes pre-quantized `(xq, xs)` via `fused_swiglu53_gate_up_swiglu_prequant` when pre-quantized once per head.
      2. `_rotate256_quant_int8_1pass_kernel`: fuses ConvRot-256 (orthonormal Radix-4 H4/2 butterfly) + per-row INT8 quant in ONE register pass!
      3. `unpack_lm5_bp_to_int8` + `fast_grouped_mm_int8_w8a8_prequant` for W_down.
  - `2step` (forced via `MAGI2_SWIGLU535_MODE=2step` or `avg_m > FUSED_M_THRESHOLD`):
      1. `unpack_swiglu53_to_int8` (zero float math, runs ONCE per expert) + `fast_grouped_mm_int8_w8a8(_prequant)`.
      2. `_swiglu7_rot256_quant_int8_1pass_kernel`: fuses SwiGLU7 + ConvRot-256 (orthonormal Radix-4 H4/2 butterfly) + per-row INT8 quant in ONE
         register pass (eliminating the entire [M, 2048] BF16 write+read buffer and BF16 rounding!).
      3. `unpack_lm5_bp_to_int8` + `fast_grouped_mm_int8_w8a8_prequant` for W_down.

Importing this module never initializes CUDA.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Optional

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except (ImportError, OSError, RuntimeError):
    triton = None

# Exact universal symmetric Gaussian N(0,1) Lloyd-Max codebooks scaled to [-127, 127].
LUT5_VALUES = (
    -127, -102, -85, -73, -62, -54, -46, -39,
    -33, -28, -23, -18, -14, -10, -6, -2,
    2, 6, 10, 14, 18, 23, 28, 33,
    39, 46, 54, 62, 73, 85, 102, 127,
)
LUT3_VALUES = (-127, -79, -45, -14, 14, 45, 79, 127)

# Crossover tokens/expert below which fused register-dequant beats 2-step unpack + W8A8.
# With Radix-4 butterfly + BM=128 + reg-LUT3, fused beats 2-step across every measured regime
# (64..15,468+ tok/exp), so auto mode always selects fused unless overridden.
FUSED_M_THRESHOLD = int(os.environ.get("MAGI2_SWIGLU535_FUSED_M", "1000000"))

_failed_swiglu535 = set()


def get_universal_luts(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (lut5_int8 [32], lut3_int8 [8]) on the requested device."""
    lut5 = torch.tensor(LUT5_VALUES, dtype=torch.int8, device=device)
    lut3 = torch.tensor(LUT3_VALUES, dtype=torch.int8, device=device)
    return lut5, lut3


@lru_cache(maxsize=16)
def _h256(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    base = 1.0 - 2.0 * torch.eye(4, dtype=torch.float32, device="cpu").flip(1)
    h16 = torch.kron(base, base)
    return torch.kron(h16, h16).div_(16.0).to(device=device, dtype=dtype)


@lru_cache(maxsize=8)
def _h16_fp32(device: torch.device) -> torch.Tensor:
    base = 1.0 - 2.0 * torch.eye(4, dtype=torch.float32, device="cpu").flip(1)
    return (torch.kron(base, base) / 4.0).to(device=device, dtype=torch.float32).contiguous()


def rotate256_weights(w: torch.Tensor) -> torch.Tensor:
    """Apply ConvRot-256 orthogonal Hadamard rotation along the last dimension."""
    if w.shape[-1] % 256 != 0:
        raise ValueError(f"ConvRot-256 requires last dim divisible by 256, got {tuple(w.shape)}")
    h = _h256(w.device, w.dtype)
    return torch.mm(w.reshape(-1, 256), h.T).view_as(w)


def _h4_convrot_step_torch(x: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch reference matching Triton `_h4_convrot_step` over [..., N_BLKS, 64, 4]."""
    x0, x1, x2, x3 = x.unbind(dim=-1)
    s = 0.5 * ((x0 + x1) + (x2 + x3))
    y = torch.stack((s - x3, s - x2, s - x1, s - x0), dim=-1)
    return y.transpose(-2, -1).reshape(x.shape)


def rotate256_radix4_ref(w: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch Radix-4 H4/2 butterfly reference matching Triton 1-pass ConvRot-256."""
    if w.shape[-1] % 256 != 0:
        raise ValueError(f"ConvRot-256 requires last dim divisible by 256, got {tuple(w.shape)}")
    orig_shape = w.shape
    n_blks = orig_shape[-1] // 256
    x = w.float().reshape(-1, n_blks, 64, 4)
    for _ in range(4):
        x = _h4_convrot_step_torch(x)
    return x.reshape(orig_shape).to(w.dtype)


# =============================================================================
# Quantizers / Packers (matching mesmertech/convrot.py conventions)
# =============================================================================

@torch.no_grad()
def quantize_int8_convrot(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D [N, K] weight to ConvRot-256 INT8 matching mesmertech/convrot.py bit-for-bit."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(w.shape)}")
    rot = rotate256_weights(w.float())
    peak = rot.abs().amax(dim=1, keepdim=True)
    scale = peak.div_(127.0).clamp_min_(1e-30)
    codes = rot.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
    return codes.contiguous(), scale.float().contiguous()


@torch.no_grad()
def _quantize_rows_lut(w_rot_fp32: torch.Tensor, lut_i8: torch.Tensor, iters: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal per-row MSE-fitted Lloyd-Max quantization along the last dimension."""
    lf = lut_i8.to(device=w_rot_fp32.device, dtype=torch.float32)
    rms = w_rot_fp32.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min_(1e-12)
    cmax_norm = 3.20 if lf.numel() == 32 else 2.15
    s = rms * (cmax_norm / 127.0)
    mids = 0.5 * (lf[:-1] + lf[1:])
    for _ in range(iters):
        codes = torch.bucketize(w_rot_fp32 / s, mids)
        q = lf[codes]
        denom = (q * q).sum(dim=-1, keepdim=True).clamp_min_(1e-12)
        s = ((w_rot_fp32 * q).sum(dim=-1, keepdim=True) / denom).clamp_min_(1e-30)
    codes = torch.bucketize(w_rot_fp32 / s, mids).to(torch.uint8)
    return codes, s.squeeze(-1).float().contiguous()


@torch.no_grad()
def pack_swiglu53_gate_up(
    w_gu: torch.Tensor,
    *,
    already_rotated: bool = False,
    lut5_i8: Optional[torch.Tensor] = None,
    lut3_i8: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and pack W_gate_up [E, 2*F, K] -> (packed [E, F, K] uint8, scales [E, 2*F] fp32, lut5, lut3)."""
    if w_gu.ndim != 3 or w_gu.shape[1] % 2 != 0:
        raise ValueError(f"Expected 3D [E, 2*F, K], got {tuple(w_gu.shape)}")
    dev = w_gu.device
    if lut5_i8 is None or lut3_i8 is None:
        lut5_i8, lut3_i8 = get_universal_luts(dev)
    else:
        lut5_i8 = lut5_i8.to(dev)
        lut3_i8 = lut3_i8.to(dev)

    f = w_gu.shape[1] // 2
    wf = w_gu.float()
    if not already_rotated:
        wf = rotate256_weights(wf)
    cg, sg = _quantize_rows_lut(wf[:, :f, :], lut5_i8)
    cu, su = _quantize_rows_lut(wf[:, f:, :], lut3_i8)
    packed = ((cg & 31) | ((cu & 7) << 5)).contiguous()
    scales = torch.cat([sg, su], dim=1).contiguous()
    return packed, scales, lut5_i8, lut3_i8


@torch.no_grad()
def pack_lm5_bitplane_down(
    w_dn: torch.Tensor,
    *,
    already_rotated: bool = False,
    lut5_i8: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and pack W_down [E, N, K] -> (lo [E, N, K//2] uint8, hi [E, N, K//8] uint8, scales [E, N] fp32, lut5)."""
    if w_dn.ndim != 3 or w_dn.shape[-1] % 8 != 0:
        raise ValueError(f"Expected 3D [E, N, K] with K % 8 == 0, got {tuple(w_dn.shape)}")
    dev = w_dn.device
    if lut5_i8 is None:
        lut5_i8, _ = get_universal_luts(dev)
    else:
        lut5_i8 = lut5_i8.to(dev)

    wf = w_dn.float()
    if not already_rotated:
        wf = rotate256_weights(wf)
    codes, scales = _quantize_rows_lut(wf, lut5_i8)

    lo_nib = codes & 15
    lo_pairs = lo_nib.reshape(*codes.shape[:-1], -1, 2)
    w_lo = (lo_pairs[..., 0] | (lo_pairs[..., 1] << 4)).contiguous()

    hi_bit = (codes >> 4) & 1
    hi_oct = hi_bit.reshape(*codes.shape[:-1], -1, 8)
    shifts = torch.arange(8, device=dev, dtype=torch.uint8)
    w_hi = (hi_oct << shifts).sum(dim=-1).to(torch.uint8).contiguous()
    return w_lo, w_hi, scales, lut5_i8


# =============================================================================
# Triton Kernels
# =============================================================================

if triton is not None:
    @triton.jit
    def _unpack_swiglu53_to_int8_kernel(
        Packed_ptr,   # [E, F, K] uint8
        Lut5_ptr,     # [32] int8
        Lut3_ptr,     # [8] int8
        OutQ_ptr,     # [E, 2*F, K] int8
        F_ROWS: tl.constexpr,
        K_COLS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row_blocks = (F_ROWS * K_COLS) // BLOCK
        e = pid // row_blocks
        off = (pid % row_blocks) * BLOCK + tl.arange(0, BLOCK)
        raw = tl.load(Packed_ptr + e * (F_ROWS * K_COLS) + off).to(tl.int32)
        g = tl.load(Lut5_ptr + (raw & 31))
        # Decode 8-entry LUT3 purely in registers (2x uint32 words) to halve L1 gather pressure.
        p3 = Lut3_ptr.to(tl.pointer_type(tl.uint32))
        l3_0 = tl.load(p3 + 0)
        l3_1 = tl.load(p3 + 1)
        c3 = raw >> 5
        word3 = tl.where(c3 < 4, l3_0, l3_1)
        u = (word3 >> ((c3 & 3).to(tl.uint32) * 8)).to(tl.int8)
        dst_e = OutQ_ptr + e * (2 * F_ROWS * K_COLS)
        tl.store(dst_e + off, g)
        tl.store(dst_e + F_ROWS * K_COLS + off, u)

    @triton.jit
    def _unpack_lm5_bitplane_to_int8_kernel(
        Lo_ptr,       # [..., K//2] uint8 (4-byte aligned -> 8 nibbles per uint32)
        Hi_ptr,       # [..., K//8] uint8
        Lut5_ptr,     # [32] int8
        OutQ_ptr,     # [..., K] int8
        BLOCK_HI: tl.constexpr,
    ):
        base_hi = tl.program_id(0).to(tl.int64) * BLOCK_HI
        offs_hi = base_hi + tl.arange(0, BLOCK_HI)
        # Coalesced uint32 Lo load (8 nibbles/word) + coalesced uint8 Hi load (8 bits/byte).
        lo_u32 = tl.load(Lo_ptr.to(tl.pointer_type(tl.uint32)) + offs_hi)
        hi_u8 = tl.load(Hi_ptr + offs_hi).to(tl.uint32)
        k = tl.arange(0, 8)[None, :].to(tl.uint32)
        lo_nib = (lo_u32[:, None] >> (k * 4)) & 15
        hi_bit = (hi_u8[:, None] >> k) & 1
        code5 = (lo_nib | (hi_bit << 4)).to(tl.int32)
        val = tl.load(Lut5_ptr + code5)
        out_offs = base_hi * 8 + tl.arange(0, BLOCK_HI)[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(OutQ_ptr + out_offs, val)

    @triton.jit
    def _fused_swiglu53_w8a8_grouped_kernel(
        Xq_ptr,       # [M, K] int8
        Xs_ptr,       # [M] fp32
        Wpack_ptr,    # [E, F, K] uint8
        Wscale_ptr,   # [E, 2*F] fp32
        Lut5_ptr,     # [32] int8
        Lut3_ptr,     # [8] int8
        Out_ptr,      # [M, F] bf16
        Tiles_ptr,    # [num_tiles, 3] int32
        num_tiles,
        F_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_blocks = F_DIM // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)

        start = tl.load(Tiles_ptr + tile * 3)
        end = tl.load(Tiles_ptr + tile * 3 + 1)
        expert = tl.load(Tiles_ptr + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)

        # Load 8-entry LUT3 once into 2x uint32 registers (eliminates 50% of L1 gather loads in K-loop).
        p3 = Lut3_ptr.to(tl.pointer_type(tl.uint32))
        l3_0 = tl.load(p3 + 0)
        l3_1 = tl.load(p3 + 1)

        w_base = Wpack_ptr + expert * (F_DIM * K_DIM)
        acc_g = tl.zeros((BM, BN), tl.int32)
        acc_u = tl.zeros((BM, BN), tl.int32)

        for t in range(0, K_DIM // BK):
            k_off = kk[None, :] + t * BK
            a = tl.load(Xq_ptr + row[:, None] * K_DIM + k_off, mask=row[:, None] < end, other=0)
            raw = tl.load(w_base + col[:, None] * K_DIM + k_off).to(tl.int32)
            bg = tl.load(Lut5_ptr + (raw & 31))
            c3 = raw >> 5
            word3 = tl.where(c3 < 4, l3_0, l3_1)
            bu = (word3 >> ((c3 & 3).to(tl.uint32) * 8)).to(tl.int8)
            acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)
            acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)

        xs = tl.load(Xs_ptr + row, mask=row < end, other=0.0)
        s_base = Wscale_ptr + expert * (2 * F_DIM)
        sg = tl.load(s_base + col)
        su = tl.load(s_base + F_DIM + col)

        gate = acc_g.to(tl.float32) * (xs[:, None] * sg[None, :])
        up = acc_u.to(tl.float32) * (xs[:, None] * su[None, :])
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        h = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out_ptr + row[:, None] * F_DIM + col[None, :], h.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _h4_convrot_step(x, N_BLKS: tl.constexpr):
        """One orthonormal (H4 / 2) Radix-4 ConvRot butterfly stage + cyclic axis shift.

        H4 = ones(4, 4) - 2 * flip_eye(4) -> (H4 / 2) @ x = 0.5 * sum(x) - reversed(x).
        Applying 4 stages over [N_BLKS, 64, 4] computes exact H256 = (H4 / 2)^(x 4) in pure FP32
        in 7 FLOPs/element (vs 64 FLOPs/element for H16 @ X @ H16) with zero H16 matrix loads!
        """
        t = tl.reshape(x, (N_BLKS, 64, 2, 2))
        e, o = tl.split(t)
        x0, x2 = tl.split(e)
        x1, x3 = tl.split(o)
        s = 0.5 * ((x0 + x1) + (x2 + x3))
        y0 = s - x3
        y1 = s - x2
        y2 = s - x1
        y3 = s - x0
        p0 = tl.join(y0, y2)
        p1 = tl.join(y1, y3)
        y = tl.reshape(tl.join(p0, p1), (N_BLKS, 64, 4))
        return tl.reshape(tl.trans(y, 0, 2, 1), (N_BLKS, 64, 4))

    @triton.jit
    def _rotate256_quant_int8_1pass_kernel(
        X_ptr,    # [M, D] bf16 (stride (stride_xm, 1))
        OutQ_ptr, # [M, D] int8 (contiguous)
        OutS_ptr, # [M] fp32
        stride_xm,
        D: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        """Single-pass register-resident ConvRot-256 (Radix-4 H4/2) + per-row INT8 quant."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, D)
        h = tl.load(X_ptr + row * stride_xm + offs).to(tl.float32)

        x = tl.reshape(h, (N_BLKS, 64, 4))
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        rot = tl.reshape(x, (D,))

        amax = tl.max(tl.abs(rot))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(rot * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutS_ptr + row, scale)
        tl.store(OutQ_ptr + row * D + offs, q)

    @triton.jit
    def _swiglu7_rot256_quant_int8_1pass_kernel(
        Pair_ptr,  # [M, 2*F] bf16
        OutQ_ptr,  # [M, F] int8
        OutS_ptr,  # [M] fp32
        F_DIM: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        """Single-pass fused SwiGLU7 + ConvRot-256 (Radix-4 H4/2) + per-row INT8 quant.

        Reads Pair ONCE, performs exact pure-FP32 ConvRot-256 in registers, writes OutQ + OutS directly.
        """
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, F_DIM)
        p_base = row * (2 * F_DIM)
        g = tl.load(Pair_ptr + p_base + offs).to(tl.float32)
        u = tl.load(Pair_ptr + p_base + F_DIM + offs).to(tl.float32)
        g = tl.minimum(g, 7.0)
        u = tl.clamp(u, -7.0, 7.0)
        h = g * tl.sigmoid(1.702 * g) * (u + 1.0)

        x = tl.reshape(h, (N_BLKS, 64, 4))
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        x = _h4_convrot_step(x, N_BLKS)
        rot = tl.reshape(x, (F_DIM,))

        amax = tl.max(tl.abs(rot))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(rot * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutS_ptr + row, scale)
        tl.store(OutQ_ptr + row * F_DIM + offs, q)

    @triton.jit
    def _rotate256_quant_int8_kernel(
        X_ptr,    # [M, D] bf16 (stride (stride_xm, 1))
        H16_ptr,  # [16, 16] fp32
        OutQ_ptr, # [M, D] int8 (contiguous)
        OutS_ptr, # [M] fp32
        stride_xm,
        D: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        h16 = tl.load(H16_ptr + idx)
        in_base = row * stride_xm
        out_base = row * D

        amax = 0.0
        for b in tl.static_range(N_BLKS):
            v = tl.load(X_ptr + in_base + b * 256 + idx).to(tl.float32)
            rot = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
            amax = tl.maximum(amax, tl.max(tl.abs(rot)))

        scale = tl.maximum(amax / 127.0, 1e-8)
        inv = 1.0 / scale
        tl.store(OutS_ptr + row, scale)

        for b in tl.static_range(N_BLKS):
            v = tl.load(X_ptr + in_base + b * 256 + idx).to(tl.float32)
            rot = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
            q = tl.clamp(libdevice.rint(rot * inv), -127.0, 127.0).to(tl.int8)
            tl.store(OutQ_ptr + out_base + b * 256 + idx, q)

    @triton.jit
    def _swiglu7_rot256_quant_int8_kernel(
        Pair_ptr,  # [M, 2*F] bf16
        H16_ptr,   # [16, 16] fp32
        OutQ_ptr,  # [M, F] int8
        OutS_ptr,  # [M] fp32
        F_DIM: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        """Fallback 2-pass SwiGLU7 + ConvRot-256 + per-row INT8 quant for non-pow2 or D > 4096."""
        row = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        h16 = tl.load(H16_ptr + idx)
        p_base = row * (2 * F_DIM)
        o_base = row * F_DIM

        amax = 0.0
        for b in tl.static_range(N_BLKS):
            g = tl.load(Pair_ptr + p_base + b * 256 + idx).to(tl.float32)
            u = tl.load(Pair_ptr + p_base + F_DIM + b * 256 + idx).to(tl.float32)
            g = tl.minimum(g, 7.0)
            u = tl.clamp(u, -7.0, 7.0)
            h = g * tl.sigmoid(1.702 * g) * (u + 1.0)
            rot = tl.dot(tl.dot(h16, h, input_precision="ieee"), h16, input_precision="ieee")
            amax = tl.maximum(amax, tl.max(tl.abs(rot)))

        scale = tl.maximum(amax / 127.0, 1e-8)
        inv = 1.0 / scale
        tl.store(OutS_ptr + row, scale)

        for b in tl.static_range(N_BLKS):
            g = tl.load(Pair_ptr + p_base + b * 256 + idx).to(tl.float32)
            u = tl.load(Pair_ptr + p_base + F_DIM + b * 256 + idx).to(tl.float32)
            g = tl.minimum(g, 7.0)
            u = tl.clamp(u, -7.0, 7.0)
            h = g * tl.sigmoid(1.702 * g) * (u + 1.0)
            rot = tl.dot(tl.dot(h16, h, input_precision="ieee"), h16, input_precision="ieee")
            q = tl.clamp(libdevice.rint(rot * inv), -127.0, 127.0).to(tl.int8)
            tl.store(OutQ_ptr + o_base + b * 256 + idx, q)


# =============================================================================
# Python Wrappers & Adaptive MoE Dispatcher
# =============================================================================

def unpack_swiglu53_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode `swiglu_53_convrot` [packed, scales, lut5, lut3] -> (int8 [E, 2*F, K], fp32 [E, 2*F])."""
    if triton is None or len(data) != 4:
        return None
    packed, scales, lut5, lut3 = data
    if (
        not packed.is_cuda
        or torch.version.hip
        or packed.device in _failed_swiglu535
        or packed.ndim != 3
        or packed.dtype != torch.uint8
        or scales.dtype != torch.float32
        or lut5.dtype != torch.int8
        or lut3.dtype != torch.int8
        or lut5.shape != (32,)
        or lut3.shape != (8,)
        or lut3.data_ptr() % 4 != 0
        or not (packed.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous() and lut3.is_contiguous())
        or torch.cuda.get_device_capability(packed.device)[0] < 8
    ):
        return None
    e, f_dim, k_dim = packed.shape
    if e == 0 or (f_dim * k_dim) % 1024 != 0 or tuple(scales.shape) != (e, 2 * f_dim):
        return None
    block = 2048 if (f_dim * k_dim) % 2048 == 0 else 1024
    try:
        with torch.cuda.device(packed.device):
            out_q = torch.empty((e, 2 * f_dim, k_dim), dtype=torch.int8, device=packed.device)
            _unpack_swiglu53_to_int8_kernel[(e * (f_dim * k_dim // block),)](
                packed, lut5, lut3, out_q, f_dim, k_dim, block, num_warps=4,
            )
        return out_q, scales
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(packed.device)
        log.warning("unpack_swiglu53_to_int8 failed on %s: %s", packed.device, exc)
        return None


def unpack_lm5_bp_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode `lm5_bp_convrot` [lo, hi, scales, lut5] -> (int8 [E, N, K], fp32 [E, N])."""
    if triton is None or len(data) != 4:
        return None
    lo, hi, scales, lut5 = data
    if (
        not lo.is_cuda
        or torch.version.hip
        or lo.device in _failed_swiglu535
        or lo.ndim != 3
        or lo.dtype != torch.uint8
        or hi.dtype != torch.uint8
        or scales.dtype != torch.float32
        or lut5.dtype != torch.int8
        or lut5.shape != (32,)
        or lo.data_ptr() % 4 != 0
        or not (lo.is_contiguous() and hi.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous())
        or torch.cuda.get_device_capability(lo.device)[0] < 8
    ):
        return None
    e, n_dim, k_half = lo.shape
    k_dim = k_half * 2
    if (
        e == 0
        or k_dim % 8 != 0
        or tuple(hi.shape) != (e, n_dim, k_dim // 8)
        or tuple(scales.shape) != (e, n_dim)
        or hi.numel() % 128 != 0
    ):
        return None
    hi_n = hi.numel()
    block_hi = 512 if hi_n % 512 == 0 else (256 if hi_n % 256 == 0 else 128)
    try:
        with torch.cuda.device(lo.device):
            out_q = torch.empty((e, n_dim, k_dim), dtype=torch.int8, device=lo.device)
            _unpack_lm5_bitplane_to_int8_kernel[(hi_n // block_hi,)](
                lo, hi, lut5, out_q, block_hi, num_warps=4,
            )
        return out_q, scales
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(lo.device)
        log.warning("unpack_lm5_bp_to_int8 failed on %s: %s", lo.device, exc)
        return None


def rotate256_quant_int8(x: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused ConvRot-256 + per-row INT8 quantization: [M, D] bf16 -> ([M, D] int8, [M] fp32).

    Accepts strided rows as long as the last dimension is contiguous (`x.stride(1) == 1`),
    allowing zero-copy per-head reads directly from `x_heads[:, h]`.
    """
    if (
        triton is None
        or not x.is_cuda
        or torch.version.hip
        or x.device in _failed_swiglu535
        or x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] % 256 != 0
        or x.stride(1) != 1
    ):
        return None
    m, d = x.shape
    stride_xm = x.stride(0)
    n_blks = d // 256
    is_pow2 = (n_blks & (n_blks - 1)) == 0
    try:
        with torch.cuda.device(x.device):
            xq = torch.empty((m, d), dtype=torch.int8, device=x.device)
            xs = torch.empty((m,), dtype=torch.float32, device=x.device)
            if is_pow2 and d <= 4096:
                _rotate256_quant_int8_1pass_kernel[(m,)](
                    x, xq, xs, stride_xm, D=d, N_BLKS=n_blks, num_warps=2 if d <= 2048 else 4,
                )
            else:
                _rotate256_quant_int8_kernel[(m,)](
                    x, _h16_fp32(x.device), xq, xs, stride_xm, D=d, N_BLKS=n_blks, num_warps=4,
                )
        return xq, xs
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(x.device)
        log.warning("rotate256_quant_int8 failed on %s: %s", x.device, exc)
        return None


def swiglu7_rot256_quant_int8(pair: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused SwiGLU7 + ConvRot-256 + per-row INT8 quant: [M, 2*F] bf16 -> ([M, F] int8, [M] fp32)."""
    if (
        triton is None
        or not pair.is_cuda
        or torch.version.hip
        or pair.device in _failed_swiglu535
        or pair.ndim != 2
        or pair.shape[0] == 0
        or pair.shape[1] % 512 != 0
        or not pair.is_contiguous()
    ):
        return None
    m, two_f = pair.shape
    f_dim = two_f // 2
    n_blks = f_dim // 256
    is_pow2 = (n_blks & (n_blks - 1)) == 0
    try:
        with torch.cuda.device(pair.device):
            oq = torch.empty((m, f_dim), dtype=torch.int8, device=pair.device)
            os_ = torch.empty((m,), dtype=torch.float32, device=pair.device)
            if is_pow2 and f_dim <= 4096:
                _swiglu7_rot256_quant_int8_1pass_kernel[(m,)](
                    pair, oq, os_, F_DIM=f_dim, N_BLKS=n_blks, num_warps=2 if f_dim <= 2048 else 4,
                )
            else:
                _swiglu7_rot256_quant_int8_kernel[(m,)](
                    pair, _h16_fp32(pair.device), oq, os_, F_DIM=f_dim, N_BLKS=n_blks, num_warps=4,
                )
        return oq, os_
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(pair.device)
        log.warning("swiglu7_rot256_quant_int8 failed on %s: %s", pair.device, exc)
        return None


def fused_swiglu53_gate_up_swiglu_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    gs_sub: list[torch.Tensor],
    grp,
) -> Optional[torch.Tensor]:
    """Zero-scratch fused 5+3 W_gate_up W8A8 grouped GEMM + SwiGLU7 epilogue taking pre-quantized (xq, xs)."""
    if triton is None or len(gs_sub) != 4 or not xq.is_cuda or torch.version.hip:
        return None
    if xq.device in _failed_swiglu535:
        return None
    from .fast_grouped import _supports_fast_int8_tc

    if not _supports_fast_int8_tc(xq.device):
        return None
    packed, scales, lut5, lut3 = gs_sub
    if (
        xq.ndim != 2
        or xs.ndim != 1
        or xq.dtype != torch.int8
        or xs.dtype != torch.float32
        or xs.device != xq.device
        or xs.shape[0] != xq.shape[0]
        or packed.ndim != 3
        or packed.dtype != torch.uint8
        or scales.dtype != torch.float32
        or lut5.dtype != torch.int8
        or lut3.dtype != torch.int8
    ):
        return None
    m, k_dim = xq.shape
    e, f_dim, wk = packed.shape
    if (
        m == 0
        or wk != k_dim
        or k_dim % 64 != 0
        or f_dim % 64 != 0
        or lut3.data_ptr() % 4 != 0
        or not (xq.is_contiguous() and xs.is_contiguous())
        or not (packed.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous() and lut3.is_contiguous())
    ):
        return None

    try:
        with torch.cuda.device(xq.device):
            active_e = max(1, sum(1 for c in grp.counts if c > 0))
            avg_m = m / active_e
            if avg_m >= 96:
                bm = 128
            elif avg_m >= 48:
                bm = 64
            else:
                bm = 32
            bn, bk = 64, 64
            tab = grp.device_table(xq.device, bm=bm)
            num_tiles = int(tab.shape[0])
            if num_tiles == 0:
                return torch.empty((0, f_dim), dtype=torch.bfloat16, device=xq.device)
            out = torch.empty((m, f_dim), dtype=torch.bfloat16, device=xq.device)
            _fused_swiglu53_w8a8_grouped_kernel[(num_tiles * (f_dim // bn),)](
                xq, xs, packed, scales, lut5, lut3, out, tab, num_tiles,
                f_dim, k_dim, bm, bn, bk, 4, num_warps=4, num_stages=3,
            )
            return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(xq.device)
        log.warning("fused_swiglu53_gate_up_swiglu_prequant failed on %s: %s", xq.device, exc)
        return None


def fused_swiglu53_gate_up_swiglu(
    x_bf16: torch.Tensor,
    gs_sub: list[torch.Tensor],
    grp,
) -> Optional[torch.Tensor]:
    """Zero-scratch fused 5+3 W_gate_up W8A8 grouped GEMM + SwiGLU7 epilogue -> [M, F] bf16."""
    if triton is None or len(gs_sub) != 4 or not x_bf16.is_cuda or torch.version.hip:
        return None
    if x_bf16.device in _failed_swiglu535:
        return None
    from .fast_grouped import _quant_rows_int8_1pass_kernel, _supports_fast_int8_tc

    if not _supports_fast_int8_tc(x_bf16.device):
        return None
    packed, scales, lut5, lut3 = gs_sub
    m, k_dim = x_bf16.shape
    e, f_dim, wk = packed.shape
    if (
        m == 0
        or wk != k_dim
        or k_dim % 64 != 0
        or f_dim % 64 != 0
        or lut3.data_ptr() % 4 != 0
        or not x_bf16.is_contiguous()
        or not (packed.is_contiguous() and scales.is_contiguous() and lut5.is_contiguous() and lut3.is_contiguous())
    ):
        return None

    try:
        with torch.cuda.device(x_bf16.device):
            xq = torch.empty((m, k_dim), dtype=torch.int8, device=x_bf16.device)
            xs = torch.empty((m,), dtype=torch.float32, device=x_bf16.device)
            bk_q = triton.next_power_of_2(k_dim)
            _quant_rows_int8_1pass_kernel[(m,)](x_bf16, xq, xs, m, K=k_dim, BLOCK_K=bk_q, num_warps=4)
        return fused_swiglu53_gate_up_swiglu_prequant(xq, xs, gs_sub, grp)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_swiglu535.add(x_bf16.device)
        log.warning("fused_swiglu53_gate_up_swiglu failed on %s: %s", x_bf16.device, exc)
        return None


def should_use_fused_gate_up(grp) -> bool:
    """Choose between fused 5+3 register-dequant (low/medium M) and 2-step unpack+W8A8 (high M)."""
    mode = os.environ.get("MAGI2_SWIGLU535_MODE", "auto").strip().lower()
    if mode == "fused":
        return True
    if mode == "2step":
        return False
    active_e = max(1, sum(1 for c in grp.counts if c > 0))
    avg_m = grp.rows / active_e
    return avg_m <= FUSED_M_THRESHOLD
