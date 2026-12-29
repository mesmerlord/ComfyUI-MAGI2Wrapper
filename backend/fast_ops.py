"""Fused Triton elementwise kernels for MAGI-2 mHC hyper-connections and expert scatter-add.

Eliminates intermediate FP32 full-residual copies during HyperConnection pre/post
and avoids allocating temporary [M, D] FP32 buffers during routed expert accumulation.
Importing this module never initializes CUDA.
"""
from __future__ import annotations

import logging
import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_mhc = set()

if triton is not None:
    @triton.jit
    def _mhc_post_4stream_kernel(
        S_ptr,
        Out_ptr,
        Hpost_ptr,
        Hres_ptr,
        Dst_ptr,
        T,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 4-stream HyperConnection.post in registers (supports in-place Dst == S)."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        if pid_t >= T:
            return
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C

        s_base = S_ptr + pid_t * (4 * C) + cols
        s0 = tl.load(s_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_base + 3 * C, mask=mask, other=0.0).to(tl.float32)

        o = tl.load(Out_ptr + pid_t * C + cols, mask=mask, other=0.0).to(tl.float32)

        hp_base = Hpost_ptr + pid_t * 4
        hp0 = tl.load(hp_base + 0).to(tl.float32)
        hp1 = tl.load(hp_base + 1).to(tl.float32)
        hp2 = tl.load(hp_base + 2).to(tl.float32)
        hp3 = tl.load(hp_base + 3).to(tl.float32)

        hr_base = Hres_ptr + pid_t * 16
        d_base = Dst_ptr + pid_t * (4 * C) + cols

        r00 = tl.load(hr_base + 0).to(tl.float32)
        r01 = tl.load(hr_base + 1).to(tl.float32)
        r02 = tl.load(hr_base + 2).to(tl.float32)
        r03 = tl.load(hr_base + 3).to(tl.float32)
        y0 = r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + hp0 * o
        tl.store(d_base + 0 * C, y0.to(tl.bfloat16), mask=mask)

        r10 = tl.load(hr_base + 4).to(tl.float32)
        r11 = tl.load(hr_base + 5).to(tl.float32)
        r12 = tl.load(hr_base + 6).to(tl.float32)
        r13 = tl.load(hr_base + 7).to(tl.float32)
        y1 = r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + hp1 * o
        tl.store(d_base + 1 * C, y1.to(tl.bfloat16), mask=mask)

        r20 = tl.load(hr_base + 8).to(tl.float32)
        r21 = tl.load(hr_base + 9).to(tl.float32)
        r22 = tl.load(hr_base + 10).to(tl.float32)
        r23 = tl.load(hr_base + 11).to(tl.float32)
        y2 = r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + hp2 * o
        tl.store(d_base + 2 * C, y2.to(tl.bfloat16), mask=mask)

        r30 = tl.load(hr_base + 12).to(tl.float32)
        r31 = tl.load(hr_base + 13).to(tl.float32)
        r32 = tl.load(hr_base + 14).to(tl.float32)
        r33 = tl.load(hr_base + 15).to(tl.float32)
        y3 = r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + hp3 * o
        tl.store(d_base + 3 * C, y3.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rms_norm_bf16_kernel(X_ptr, Y_ptr, T, D: tl.constexpr, BLOCK_D: tl.constexpr):
        """Row-wise unscaled RMSNorm reading BF16 [T, D] and writing BF16 [T, D]."""
        row = tl.program_id(0).to(tl.int64)
        if row >= T:
            return
        base = row * D
        ss = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            v = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(v * v)
        inv = tl.math.rsqrt(ss / D + 1e-6)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            v = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(Y_ptr + base + offs, (v * inv).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mhc_pre_mix_4stream_kernel(
        S_ptr,
        H_ptr,
        Out_ptr,
        Post_ptr,
        T,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 4-stream HyperConnection pre-mix directly on BF16 s [T, 4, C]."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        if pid_t >= T:
            return
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C

        h_base = H_ptr + pid_t * 24
        w0 = tl.sigmoid(tl.load(h_base + 0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        w1 = tl.sigmoid(tl.load(h_base + 1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        w2 = tl.sigmoid(tl.load(h_base + 2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        w3 = tl.sigmoid(tl.load(h_base + 3).to(tl.float32)).to(tl.bfloat16).to(tl.float32)

        if pid_c == 0:
            p0 = (2.0 * tl.sigmoid(tl.load(h_base + 4).to(tl.float32))).to(tl.bfloat16)
            p1 = (2.0 * tl.sigmoid(tl.load(h_base + 5).to(tl.float32))).to(tl.bfloat16)
            p2 = (2.0 * tl.sigmoid(tl.load(h_base + 6).to(tl.float32))).to(tl.bfloat16)
            p3 = (2.0 * tl.sigmoid(tl.load(h_base + 7).to(tl.float32))).to(tl.bfloat16)
            p_base = Post_ptr + pid_t * 4
            tl.store(p_base + 0, p0)
            tl.store(p_base + 1, p1)
            tl.store(p_base + 2, p2)
            tl.store(p_base + 3, p3)

        s_base = S_ptr + pid_t * (4 * C) + cols
        s0 = tl.load(s_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        mixed = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3
        tl.store(Out_ptr + pid_t * C + cols, mixed.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _sinkhorn_4x4_kernel(H_ptr, Res_ptr, T, BLOCK_T: tl.constexpr):
        """Fused softmax + 20-iter 4x4 Sinkhorn in registers."""
        rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = rows < T
        eps = 1e-12
        base = H_ptr + rows * 24 + 8

        a00 = tl.load(base + 0, mask=mask, other=0.0).to(tl.float32)
        a01 = tl.load(base + 1, mask=mask, other=0.0).to(tl.float32)
        a02 = tl.load(base + 2, mask=mask, other=0.0).to(tl.float32)
        a03 = tl.load(base + 3, mask=mask, other=0.0).to(tl.float32)
        a10 = tl.load(base + 4, mask=mask, other=0.0).to(tl.float32)
        a11 = tl.load(base + 5, mask=mask, other=0.0).to(tl.float32)
        a12 = tl.load(base + 6, mask=mask, other=0.0).to(tl.float32)
        a13 = tl.load(base + 7, mask=mask, other=0.0).to(tl.float32)
        a20 = tl.load(base + 8, mask=mask, other=0.0).to(tl.float32)
        a21 = tl.load(base + 9, mask=mask, other=0.0).to(tl.float32)
        a22 = tl.load(base + 10, mask=mask, other=0.0).to(tl.float32)
        a23 = tl.load(base + 11, mask=mask, other=0.0).to(tl.float32)
        a30 = tl.load(base + 12, mask=mask, other=0.0).to(tl.float32)
        a31 = tl.load(base + 13, mask=mask, other=0.0).to(tl.float32)
        a32 = tl.load(base + 14, mask=mask, other=0.0).to(tl.float32)
        a33 = tl.load(base + 15, mask=mask, other=0.0).to(tl.float32)

        m0 = tl.maximum(tl.maximum(a00, a01), tl.maximum(a02, a03))
        a00 = tl.exp(a00 - m0); a01 = tl.exp(a01 - m0); a02 = tl.exp(a02 - m0); a03 = tl.exp(a03 - m0)
        s0 = a00 + a01 + a02 + a03
        a00 = a00 / s0 + eps; a01 = a01 / s0 + eps; a02 = a02 / s0 + eps; a03 = a03 / s0 + eps

        m1 = tl.maximum(tl.maximum(a10, a11), tl.maximum(a12, a13))
        a10 = tl.exp(a10 - m1); a11 = tl.exp(a11 - m1); a12 = tl.exp(a12 - m1); a13 = tl.exp(a13 - m1)
        s1 = a10 + a11 + a12 + a13
        a10 = a10 / s1 + eps; a11 = a11 / s1 + eps; a12 = a12 / s1 + eps; a13 = a13 / s1 + eps

        m2 = tl.maximum(tl.maximum(a20, a21), tl.maximum(a22, a23))
        a20 = tl.exp(a20 - m2); a21 = tl.exp(a21 - m2); a22 = tl.exp(a22 - m2); a23 = tl.exp(a23 - m2)
        s2 = a20 + a21 + a22 + a23
        a20 = a20 / s2 + eps; a21 = a21 / s2 + eps; a22 = a22 / s2 + eps; a23 = a23 / s2 + eps

        m3 = tl.maximum(tl.maximum(a30, a31), tl.maximum(a32, a33))
        a30 = tl.exp(a30 - m3); a31 = tl.exp(a31 - m3); a32 = tl.exp(a32 - m3); a33 = tl.exp(a33 - m3)
        s3 = a30 + a31 + a32 + a33
        a30 = a30 / s3 + eps; a31 = a31 / s3 + eps; a32 = a32 / s3 + eps; a33 = a33 / s3 + eps

        for _ in range(20):
            c0 = 1.0 / (a00 + a10 + a20 + a30 + eps)
            c1 = 1.0 / (a01 + a11 + a21 + a31 + eps)
            c2 = 1.0 / (a02 + a12 + a22 + a32 + eps)
            c3 = 1.0 / (a03 + a13 + a23 + a33 + eps)
            a00 *= c0; a10 *= c0; a20 *= c0; a30 *= c0
            a01 *= c1; a11 *= c1; a21 *= c1; a31 *= c1
            a02 *= c2; a12 *= c2; a22 *= c2; a32 *= c2
            a03 *= c3; a13 *= c3; a23 *= c3; a33 *= c3

            r0 = 1.0 / (a00 + a01 + a02 + a03 + eps)
            r1 = 1.0 / (a10 + a11 + a12 + a13 + eps)
            r2 = 1.0 / (a20 + a21 + a22 + a23 + eps)
            r3 = 1.0 / (a30 + a31 + a32 + a33 + eps)
            a00 *= r0; a01 *= r0; a02 *= r0; a03 *= r0
            a10 *= r1; a11 *= r1; a12 *= r1; a13 *= r1
            a20 *= r2; a21 *= r2; a22 *= r2; a23 *= r2
            a30 *= r3; a31 *= r3; a32 *= r3; a33 *= r3

        out = Res_ptr + rows * 16
        tl.store(out + 0, a00.to(tl.bfloat16), mask=mask)
        tl.store(out + 1, a01.to(tl.bfloat16), mask=mask)
        tl.store(out + 2, a02.to(tl.bfloat16), mask=mask)
        tl.store(out + 3, a03.to(tl.bfloat16), mask=mask)
        tl.store(out + 4, a10.to(tl.bfloat16), mask=mask)
        tl.store(out + 5, a11.to(tl.bfloat16), mask=mask)
        tl.store(out + 6, a12.to(tl.bfloat16), mask=mask)
        tl.store(out + 7, a13.to(tl.bfloat16), mask=mask)
        tl.store(out + 8, a20.to(tl.bfloat16), mask=mask)
        tl.store(out + 9, a21.to(tl.bfloat16), mask=mask)
        tl.store(out + 10, a22.to(tl.bfloat16), mask=mask)
        tl.store(out + 11, a23.to(tl.bfloat16), mask=mask)
        tl.store(out + 12, a30.to(tl.bfloat16), mask=mask)
        tl.store(out + 13, a31.to(tl.bfloat16), mask=mask)
        tl.store(out + 14, a32.to(tl.bfloat16), mask=mask)
        tl.store(out + 15, a33.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _weighted_scatter_add_kernel(
        Y_ptr,
        Idx_ptr,
        Scale_ptr,
        Acc_ptr,
        M,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused acc[idx[m]] += y[m].float() * scale[m] without temporary [M, D] fp32 buffer."""
        m = tl.program_id(0).to(tl.int64)
        if m >= M:
            return
        dst_row = tl.load(Idx_ptr + m).to(tl.int64)
        w = tl.load(Scale_ptr + m).to(tl.float32)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        y = tl.load(Y_ptr + m * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(Acc_ptr + dst_row * D + offs, y * w, mask=mask)


def mhc_post_inplace(
    s: torch.Tensor,
    out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    fast: bool = True,
) -> None:
    """In-place HyperConnection.post on s [T, 4, C] with out [T, C]."""
    T, n, C = s.shape
    if (
        fast
        and triton is not None
        and s.is_cuda
        and not torch.version.hip
        and s.device not in _failed_mhc
        and n == 4
        and s.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and s.is_contiguous()
        and out.is_contiguous()
        and h_post.is_contiguous()
        and h_res.is_contiguous()
        and torch.cuda.get_device_capability(s.device)[0] >= 8
    ):
        try:
            BLOCK_C = 512
            grid = (T, (C + BLOCK_C - 1) // BLOCK_C)
            with torch.cuda.device(s.device):
                _mhc_post_4stream_kernel[grid](
                    s, out, h_post, h_res, s, T, C=C, BLOCK_C=BLOCK_C, num_warps=4
                )
            return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_mhc.add(s.device)
            log.warning("Fused mHC post kernel unavailable on %s, using PyTorch fallback: %s", s.device, exc)

    step = 4096
    for start in range(0, T, step):
        sl = slice(start, min(T, start + step))
        mixed = torch.einsum("tij,tjc->tic", h_res[sl].float(), s[sl].float())
        mixed.addcmul_(h_post[sl].float().unsqueeze(-1), out[sl].float().unsqueeze(1))
        s[sl].copy_(mixed.to(s.dtype))


def mhc_pre_fused(
    branch,
    s: torch.Tensor,
    sizes: list[int],
    token_chunk: int,
    *,
    fast: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused HyperConnection pre-projection + 4x4 Sinkhorn without wide s.float() copies."""
    rows, n, width = s.shape
    if (
        fast
        and triton is not None
        and s.is_cuda
        and not torch.version.hip
        and s.device not in _failed_mhc
        and n == 4
        and s.dtype == torch.bfloat16
        and s.is_contiguous()
        and torch.cuda.get_device_capability(s.device)[0] >= 8
    ):
        try:
            d_wide = n * width
            h = torch.empty((rows, 24), dtype=torch.float32, device=s.device)
            proj_w = branch.proj.weight
            num_mod = branch.proj.num_modality
            bias = branch.bias
            with torch.cuda.device(s.device):
                w_bf16 = proj_w.to(torch.bfloat16)
                if num_mod > 1:
                    w_bf16 = w_bf16.view(num_mod, 24, d_wide)
                s_flat = s.view(rows, d_wide)
                offset = 0
                for mod_idx, mod_n in enumerate(sizes):
                    if not mod_n:
                        continue
                    w_m = w_bf16[mod_idx] if num_mod > 1 else w_bf16
                    for sub in range(0, mod_n, token_chunk):
                        sub_n = min(token_chunk, mod_n - sub)
                        sl = slice(offset + sub, offset + sub + sub_n)
                        xn = torch.empty((sub_n, d_wide), dtype=torch.bfloat16, device=s.device)
                        _rms_norm_bf16_kernel[(sub_n,)](s_flat[sl], xn, sub_n, D=d_wide, BLOCK_D=4096, num_warps=8)
                        h[sl] = torch.nn.functional.linear(xn, w_m).float().add_(bias)
                    offset += mod_n

                post = s.new_empty((rows, 4))
                mixed = s.new_empty((rows, width))
                BLOCK_C = 512
                _mhc_pre_mix_4stream_kernel[(rows, (width + BLOCK_C - 1) // BLOCK_C)](
                    s, h, mixed, post, rows, C=width, BLOCK_C=BLOCK_C, num_warps=4
                )
                res = s.new_empty((rows, 4, 4))
                BLOCK_T = 64
                _sinkhorn_4x4_kernel[((rows + BLOCK_T - 1) // BLOCK_T,)](
                    h, res, rows, BLOCK_T=BLOCK_T, num_warps=4
                )
            return post, res, mixed
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_mhc.add(s.device)
            log.warning("Fused mHC pre kernel unavailable on %s, using PyTorch fallback: %s", s.device, exc)

    from .stream import chunks as _chunks

    x = s.new_empty(rows, width)
    post = s.new_empty(rows, n)
    logits = s.new_empty(rows, n, n, dtype=torch.float32)
    for sl, _, counts in _chunks(sizes, token_chunk):
        post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    res = s.new_empty(logits.shape)
    for src, dst in zip(logits.split(16384), res.split(16384)):
        dst.copy_(branch.sinkhorn(src))
    return post, res, x


def weighted_scatter_add(
    acc: torch.Tensor,
    idx: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    *,
    fast: bool = True,
) -> None:
    """In-place acc.index_add_(0, idx, y.float() * scale[:, None]) with zero FP32 temp buffer."""
    m_rows, d = y.shape
    if not m_rows:
        return
    if (
        fast
        and triton is not None
        and acc.is_cuda
        and not torch.version.hip
        and acc.device not in _failed_mhc
        and acc.dtype == torch.float32
        and y.dtype == torch.bfloat16
        and y.is_contiguous()
        and acc.is_contiguous()
        and idx.is_contiguous()
        and scale.is_contiguous()
        and d <= 2048
        and torch.cuda.get_device_capability(acc.device)[0] >= 8
    ):
        try:
            with torch.cuda.device(acc.device):
                _weighted_scatter_add_kernel[(m_rows,)](
                    y, idx, scale, acc, m_rows, D=d, BLOCK_D=triton.next_power_of_2(d), num_warps=4
                )
            return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_mhc.add(acc.device)
            log.warning("Fused weighted_scatter_add unavailable on %s: %s", acc.device, exc)

    acc.index_add_(0, idx, y.float().mul_(scale[:, None]))
