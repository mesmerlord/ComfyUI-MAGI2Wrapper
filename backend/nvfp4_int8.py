"""Fused NVFP4 -> per-row INT8 unpack kernel for W8A8 MoE GEMMs on Ampere/Ada/Blackwell GPUs.

On GeForce RTX 30-series (sm_86), RTX 40-series (sm_89), and RTX 50-series (sm_120):
- BF16 (FP32-accum) Tensor Cores are throttled 2x relative to FP16-accum.
- INT8 (INT32-accum) Tensor Cores run at full 4x rate (284 / 660 / 838 TOPS).

Decoding MAGI-2's NVFP4 banks directly into per-row INT8 [E, N, K] + FP32 row scales [E, N]:
1. Cuts unpacked weight scratch VRAM & HBM bandwidth 2x vs dense BF16.
2. Feeds directly into `fast_grouped_mm_int8_w8a8` with proven full-40-layer parity.

Blackwell sm_120 native FP4 MMA hook note:
- MAGI-2 NVFP4 uses group_size=16, cuBLAS-swizzled float8_e4m3fn scales + per-expert FP32
  weight_scale_2, and high-nibble-first E2M1 packing (whereas Triton's `tl.dot_scaled` targets
  OCP MXFP4 group_size=32 e8m0 scales with low-nibble-first packing).
- Native sm_120 cuBLASLt NVFP4 MMA (`torch._scaled_mm` / `float4_e2m1fn_x2`) is exposed as a
  guarded hook (`can_use_nvfp4_native`) that defaults safely to False so Blackwell cards use
  our verified fused `unpack_nvfp4_to_int8 -> int8_w8a8` path unless explicitly verified.
Importing this module never initializes CUDA.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_nvfp4_i8 = set()

NVFP4_NATIVE_NOTE = (
    "RTX 50-series (sm_120) defaults to the verified fused unpack_nvfp4_to_int8 -> int8_w8a8 "
    "path; native sm_120 FP4 MMA remains a guarded opt-in hook pending hardware verification."
)


def can_use_nvfp4_native(capability: tuple[int, int]) -> bool:
    """Return True only when a verified native Blackwell NVFP4 grouped MMA path is active.

    Currently returns False unconditionally so sm_120 always uses the proven
    fused unpack_nvfp4_to_int8 -> int8_w8a8 path with exact MAGI-2 NVFP4 scales.
    """
    _ = capability
    return False


if triton is not None:
    @triton.jit
    def _e4m3_decode(x):
        v = x.to(tl.uint16)
        bits = ((v & 127) << 7) | ((v & 128) << 8)
        f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        return tl.where((v & 127) == 127, float("nan"), f * 256.0)

    @triton.jit
    def _e2m1_decode(x):
        bits = ((x & 7) << 9) | ((x & 8) << 12)
        return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0

    @triton.jit
    def _unpack_nvfp4_to_int8_kernel(
        Q_ptr,        # [E, N, K//2] uint8
        Scales_ptr,   # [E, N, K//16] uint8 (cuBLAS swizzled e4m3)
        Extra_ptr,    # [E] fp32
        OutQ_ptr,     # [E, N, K] int8
        OutS_ptr,     # [E, N] fp32
        N_ROWS_PER_EXP: tl.constexpr,
        WIDTH_BYTES: tl.constexpr,  # K // 2
        BLOCK_BYTES: tl.constexpr,  # power of 2 >= WIDTH_BYTES
    ):
        """One program per (expert, row): single-pass NVFP4 -> per-row symmetric INT8 + FP32 scale."""
        row = tl.program_id(0).to(tl.int64)
        offs_b = tl.arange(0, BLOCK_BYTES)
        mask_b = offs_b < WIDTH_BYTES

        raw = tl.load(Q_ptr + row * WIDTH_BYTES + offs_b, mask=mask_b, other=0).to(tl.int32)
        col = offs_b // 8
        tile = (row // 128) * (WIDTH_BYTES // 32) + (col // 4)
        s_off = tile * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + (col % 4)
        s_blk = _e4m3_decode(tl.load(Scales_ptr + s_off, mask=mask_b, other=0))
        s_exp = tl.load(Extra_ptr + row // N_ROWS_PER_EXP)
        scale = s_blk * s_exp

        v_hi = _e2m1_decode(raw >> 4) * scale
        v_lo = _e2m1_decode(raw & 15) * scale
        v_hi = tl.where(mask_b, v_hi, 0.0)
        v_lo = tl.where(mask_b, v_lo, 0.0)

        amax = tl.maximum(tl.max(tl.abs(v_hi)), tl.max(tl.abs(v_lo)))
        row_scale = tl.maximum(amax / 127.0, 1e-12)
        inv = 1.0 / row_scale

        q_hi = tl.clamp(libdevice.rint(v_hi * inv), -127.0, 127.0).to(tl.int8)
        q_lo = tl.clamp(libdevice.rint(v_lo * inv), -127.0, 127.0).to(tl.int8)
        inter = tl.interleave(q_hi, q_lo)

        offs_k = tl.arange(0, BLOCK_BYTES * 2)
        tl.store(OutQ_ptr + row * (WIDTH_BYTES * 2) + offs_k, inter, mask=offs_k < (WIDTH_BYTES * 2))
        tl.store(OutS_ptr + row, row_scale)


def unpack_nvfp4_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode packed NVFP4 bank [q, scales, extra] directly to (int8 [E, N, K], fp32 [E, N]).

    Returns None if inputs are incompatible, on Blackwell Ultra (sm_103), or if Triton is unavailable.
    """
    if triton is None or len(data) != 3:
        return None
    q, scales, extra = data
    if (
        not q.is_cuda
        or torch.version.hip
        or q.device in _failed_nvfp4_i8
        or q.ndim not in (2, 3)
        or q.dtype != torch.uint8
        or scales.dtype != torch.float8_e4m3fn
        or extra.dtype != torch.float32
        or not (q.is_contiguous() and scales.is_contiguous() and extra.is_contiguous())
        or q.shape[-2] % 128 != 0
        or q.shape[-1] % 32 != 0
        or q.shape[-1] > 2048
    ):
        return None

    major, minor = torch.cuda.get_device_capability(q.device)
    if major < 8 or (major == 10 and minor >= 3):
        return None

    width_bytes = q.shape[-1]
    k = width_bytes * 2
    n_rows_per_exp = q.shape[-2]
    total_rows = q.numel() // width_bytes
    if extra.numel() != total_rows // n_rows_per_exp:
        return None

    block_bytes = triton.next_power_of_2(width_bytes)
    try:
        with torch.cuda.device(q.device):
            out_q = torch.empty((*q.shape[:-1], k), dtype=torch.int8, device=q.device)
            out_s = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
            _unpack_nvfp4_to_int8_kernel[(total_rows,)](
                q,
                scales.view(torch.uint8),
                extra,
                out_q,
                out_s,
                N_ROWS_PER_EXP=n_rows_per_exp,
                WIDTH_BYTES=width_bytes,
                BLOCK_BYTES=block_bytes,
                num_warps=4,
            )
        return out_q, out_s
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_nvfp4_i8.add(q.device)
        log.warning("unpack_nvfp4_to_int8 failed on %s: %s", q.device, exc)
        return None
