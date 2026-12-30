"""Bit-exact fused Triton unpack for MAGI-2 W4A8-ConvRot (`asym_w4a8_int8`) -> INT8 W8A8 MoE GEMMs.

In `asym_w4a8_int8` (see backend/weights.py & unpack.py):
    q_int8 = clamp(rint(lut[code] * e4m3(s_rel)), -127, 127).to(int8)
    w_bf16 = (q_int8.float() * s_channel[..., None]).bfloat16()

Because the inner 4-bit asymmetric codebook * relative e4m3 scale is ALREADY quantized to exact
integer values in [-127, 127] with per-row FP32 `weight_s_channel`, unpacking directly to
`(out_q [..., N, K] int8, weight_s_channel [..., N] fp32)`:
  1. Has ZERO double-quantization loss (bit-exact `max_abs == 0.0` vs upstream BF16 unpack!).
  2. Needs only a SINGLE streaming pass with ZERO row-amax reduction and ZERO extra scale write.
  3. Writes HALF the HBM bytes of BF16 (1 byte vs 2 bytes/weight) and feeds straight into
     `fast_grouped_mm_int8_w8a8` (599-632 TFLOPS on RTX 5090 sm_120!).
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

_failed_w4a8_i8 = set()

if triton is not None:
    @triton.jit
    def _e4m3_decode(x):
        # Exact match to backend/unpack.py:_e4m3
        v = x.to(tl.uint16)
        bits = ((v & 127) << 7) | ((v & 128) << 8)
        f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        return tl.where((v & 127) == 127, float("nan"), f * 256.0)

    @triton.jit
    def _unpack_asym_w4a8_to_int8_kernel(
        Q_ptr,        # [..., N, K//2] int8 (contiguous)
        SRel_ptr,     # [..., N, K//16] uint8 (float8_e4m3fn bitcast)
        Lut_ptr,      # [16] fp32
        OutQ_ptr,     # [..., N, K] int8 (contiguous)
        BLOCK: tl.constexpr,  # 1024 input bytes -> 2048 output int8 values
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        v = tl.load(Q_ptr + idx).to(tl.int32)
        rel = _e4m3_decode(tl.load(SRel_ptr + (idx >> 3)))
        a = tl.load(Lut_ptr + (v & 15))
        b = tl.load(Lut_ptr + ((v >> 4) & 15))
        first = tl.clamp(libdevice.rint(a * rel), -127.0, 127.0).to(tl.int8)
        second = tl.clamp(libdevice.rint(b * rel), -127.0, 127.0).to(tl.int8)
        out = tl.interleave(first, second)
        tl.store(OutQ_ptr + base * 2 + tl.arange(0, BLOCK * 2), out)

    @triton.jit
    def _unpack_asym_w4a8_to_int8_masked_kernel(
        Q_ptr,
        SRel_ptr,
        Lut_ptr,
        OutQ_ptr,
        N_BYTES,
        BLOCK: tl.constexpr,
    ):
        base = tl.program_id(0).to(tl.int64) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        mask = idx < N_BYTES
        v = tl.load(Q_ptr + idx, mask=mask, other=0).to(tl.int32)
        rel = _e4m3_decode(tl.load(SRel_ptr + (idx >> 3), mask=mask, other=0))
        a = tl.load(Lut_ptr + (v & 15))
        b = tl.load(Lut_ptr + ((v >> 4) & 15))
        first = tl.clamp(libdevice.rint(a * rel), -127.0, 127.0).to(tl.int8)
        second = tl.clamp(libdevice.rint(b * rel), -127.0, 127.0).to(tl.int8)
        out = tl.interleave(first, second)
        out_idx = base * 2 + tl.arange(0, BLOCK * 2)
        tl.store(OutQ_ptr + out_idx, out, mask=out_idx < (N_BYTES * 2))


def unpack_asym_w4a8_to_int8(data: list[torch.Tensor]) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Decode `asym_w4a8_int8` bank/matrix [q, s_rel, s_channel, lut] bit-exact to (int8 [..., N, K], fp32 [..., N]).

    Returns None if inputs are incompatible or Triton is unavailable.
    """
    if triton is None or len(data) != 4:
        return None
    q, s_rel, s_channel, lut = data
    if (
        not q.is_cuda
        or torch.version.hip
        or q.device in _failed_w4a8_i8
        or q.ndim not in (2, 3)
        or q.dtype != torch.int8
        or s_rel.dtype != torch.float8_e4m3fn
        or s_channel.dtype != torch.float32
        or lut.dtype != torch.float32
        or lut.shape != (16,)
        or q.shape[-1] % 8 != 0
        or tuple(s_rel.shape) != (*q.shape[:-1], q.shape[-1] // 8)
        or tuple(s_channel.shape) != tuple(q.shape[:-1])
        or not (q.is_contiguous() and s_rel.is_contiguous() and s_channel.is_contiguous() and lut.is_contiguous())
        or torch.cuda.get_device_capability(q.device)[0] < 8
    ):
        return None

    n_bytes = q.numel()
    if n_bytes == 0:
        return None
    k = q.shape[-1] * 2
    BLOCK = 1024

    try:
        with torch.cuda.device(q.device):
            out_q = torch.empty((*q.shape[:-1], k), dtype=torch.int8, device=q.device)
            if n_bytes % BLOCK == 0:
                _unpack_asym_w4a8_to_int8_kernel[(n_bytes // BLOCK,)](
                    q,
                    s_rel.view(torch.uint8),
                    lut,
                    out_q,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
            else:
                _unpack_asym_w4a8_to_int8_masked_kernel[((n_bytes + BLOCK - 1) // BLOCK,)](
                    q,
                    s_rel.view(torch.uint8),
                    lut,
                    out_q,
                    n_bytes,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
        return out_q, s_channel
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_w4a8_i8.add(q.device)
        log.warning("unpack_asym_w4a8_to_int8 failed on %s: %s", q.device, exc)
        return None
