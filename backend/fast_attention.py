"""High-speed Attention with exact MAGI-2 learned softmax sinks and automatic fallback chain.

Fallback chain:
  - sm_89+ (Ada/Hopper/Blackwell, excluding B300 sm_103):
      sage_cuda_fp8 -> sage_triton -> fa2 -> PyTorch SDPA / tiled
  - sm_80/sm_86 (Ampere):
      sage_cuda -> sage_triton -> fa2 -> PyTorch SDPA / tiled
  - sm_103 (Blackwell Ultra / B300) or lossless mode:
      fa2 -> PyTorch SDPA / tiled

Importing this module never initializes CUDA or imports optional sageattention.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from .attention import attention_with_sinks as _upstream_attention_with_sinks

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_LOG2E = 1.4426950408889634

_sage_lib = None
_sage_lib_checked = False
_failed_sage_cuda = set()
_failed_sage_triton = set()
_failed_fa2 = set()


def _get_sage_lib():
    global _sage_lib, _sage_lib_checked
    if not _sage_lib_checked:
        _sage_lib_checked = True
        try:
            import sageattention
            _sage_lib = sageattention
        except Exception:
            _sage_lib = None
    return _sage_lib


def sage_capabilities() -> dict[str, bool]:
    """Lazily inspect optional sageattention CUDA kernel availability (never initializes CUDA)."""
    lib = _get_sage_lib()
    return {
        "installed": lib is not None,
        "fp8_cuda": bool(lib is not None and hasattr(lib, "sageattn_qk_int8_pv_fp8_cuda")),
        "fp16_cuda": bool(lib is not None and hasattr(lib, "sageattn_qk_int8_pv_fp16_cuda")),
        "triton": triton is not None,
    }


if triton is not None:
    @triton.jit
    def _quant_per_block_int8_kernel(
        X_ptr,
        Q_ptr,
        Scale_ptr,
        S,
        H,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        stride_xs,
        stride_xh,
        stride_qs,
        stride_qh,
        stride_sc_h,
        stride_sc_b,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_s = pid_b * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, D)
        mask = offs_s[:, None] < S
        x = tl.load(
            X_ptr + offs_s[:, None].to(tl.int64) * stride_xs + pid_h.to(tl.int64) * stride_xh + offs_d[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        q = tl.extra.cuda.libdevice.rint(x * inv_scale)
        q = tl.clamp(q, -127.0, 127.0).to(tl.int8)
        tl.store(
            Q_ptr + offs_s[:, None].to(tl.int64) * stride_qs + pid_h.to(tl.int64) * stride_qh + offs_d[None, :],
            q,
            mask=mask,
        )
        tl.store(Scale_ptr + pid_h.to(tl.int64) * stride_sc_h + pid_b * stride_sc_b, scale)

    @triton.jit
    def _sage_sink_attn_kernel(
        Q_int8_ptr,
        K_int8_ptr,
        V_fp16_ptr,
        Q_scale_ptr,
        K_scale_ptr,
        Sink_ptr,
        SinkShift_ptr,
        Out_ptr,
        S,
        Hq,
        Hkv,
        SM_SCALE_LOG2E: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_FP16_ACC: tl.constexpr,
    ):
        """GQA SageAttention with INT8 Q@K^T, FP16 P@V, and exact MAGI-2 softmax sink."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        gqa_ratio = Hq // Hkv
        kv_h = pid_h // gqa_ratio

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < S

        stride_qs = Hq * D
        stride_ks = Hkv * D

        q_ptrs = Q_int8_ptr + offs_m[:, None].to(tl.int64) * stride_qs + pid_h * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0)

        num_m_blocks = tl.cdiv(S, BLOCK_M)
        num_n_blocks = tl.cdiv(S, BLOCK_N)
        q_scale = tl.load(Q_scale_ptr + pid_h.to(tl.int64) * num_m_blocks + pid_m)
        q_scale_sm = q_scale * SM_SCALE_LOG2E

        sink_h = tl.load(Sink_ptr + pid_h).to(tl.float32)
        if HAS_SHIFT:
            shift = tl.load(
                SinkShift_ptr + offs_m.to(tl.int64) * Hq + pid_h,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            m_i = (sink_h - shift) * 1.4426950408889634
        else:
            m_i = tl.full((BLOCK_M,), sink_h * 1.4426950408889634, dtype=tl.float32)
        l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        k_scale_base = K_scale_ptr + kv_h.to(tl.int64) * num_n_blocks
        k_base = K_int8_ptr + kv_h * D
        v_base = V_fp16_ptr + kv_h * D

        for n_block in range(0, num_n_blocks):
            offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S

            k_ptrs = k_base + offs_n[None, :].to(tl.int64) * stride_ks + offs_d[:, None]
            k_t = tl.load(k_ptrs, mask=mask_n[None, :], other=0)

            qk_int32 = tl.dot(q, k_t, out_dtype=tl.int32)
            k_scale = tl.load(k_scale_base + n_block)
            qk = qk_int32.to(tl.float32) * (q_scale_sm * k_scale)
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = v_base + offs_n[:, None].to(tl.int64) * stride_ks + offs_d[None, :]
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            if USE_FP16_ACC:
                pv = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
                acc = acc + pv.to(tl.float32)
            else:
                acc = tl.dot(p.to(tl.float16), v, acc)
            m_i = m_ij

        out = acc / l_i[:, None]
        out_ptrs = Out_ptr + offs_m[:, None].to(tl.int64) * stride_qs + pid_h * D + offs_d[None, :]
        tl.store(out_ptrs, out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _apply_sink_lse_kernel(
        Val_ptr,     # [S, Hq, D] bf16/fp16 (contiguous)
        Lse_ptr,     # [Hq, S_lse] fp32 (contiguous)
        Sink_ptr,    # [Hq] fp32
        Out_ptr,     # [S, Hq, D] bf16/fp16 (contiguous)
        S,
        S_lse,
        Hq: tl.constexpr,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """Fused MAGI-2 sink scaling: out[s, h, :] = val[s, h, :] * sigmoid(lse[h, s] - sink[h])."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, D)
        mask_s = offs_s < S
        lse = tl.load(Lse_ptr + pid_h * S_lse + offs_s, mask=mask_s, other=0.0).to(tl.float32)
        sink = tl.load(Sink_ptr + pid_h).to(tl.float32)
        mass = tl.sigmoid(lse - sink)
        ptrs = (offs_s[:, None] * Hq + pid_h) * D + offs_d[None, :]
        v = tl.load(Val_ptr + ptrs, mask=mask_s[:, None], other=0.0).to(tl.float32)
        tl.store(Out_ptr + ptrs, (v * mass[:, None]).to(Out_ptr.dtype.element_ty), mask=mask_s[:, None])


def sage_sink_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    smooth_k: bool = True,
    fp16_acc: bool = True,
    reuse_query: bool = False,
) -> Optional[torch.Tensor]:
    """INT8-QK + FP16-PV Triton SageAttention with exact MAGI-2 softmax sink."""
    if triton is None or not q.is_cuda or torch.version.hip or q.device in _failed_sage_triton:
        return None
    major, minor = torch.cuda.get_device_capability(q.device)
    if major < 8 or (major == 10 and minor >= 3):
        return None
    rows, hq, dim = q.shape
    if dim not in (64, 128, 256):
        return None
    hkv = k.shape[1]
    if reuse_query and q.is_contiguous() and all(
        q.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
        for other in (k, v, sinks)
    ):
        out = q
    else:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if valid < rows:
        out[valid:].zero_()
    if valid == 0:
        return out

    try:
        qv = q[:valid].contiguous()
        kv = k[:valid].contiguous()
        vv = v[:valid].to(torch.float16).contiguous()
        sinks_f = sinks.float().contiguous()

        if smooth_k:
            k_mean = kv.float().mean(dim=0, keepdim=True)
            kv_smooth = (kv.float() - k_mean).to(kv.dtype).contiguous()
            gqa = hq // hkv
            km_exp = k_mean[0].repeat_interleave(gqa, dim=0)
            sink_shift = torch.einsum("shd,hd->sh", qv.float(), km_exp).mul_(dim ** -0.5).contiguous()
        else:
            kv_smooth = kv
            sink_shift = sinks_f

        BLOCK_M = 128
        BLOCK_N = 64
        num_m = (valid + BLOCK_M - 1) // BLOCK_M
        num_n = (valid + BLOCK_N - 1) // BLOCK_N

        q_int8 = torch.empty((valid, hq, dim), dtype=torch.int8, device=q.device)
        k_int8 = torch.empty((valid, hkv, dim), dtype=torch.int8, device=q.device)
        q_scale = torch.empty((hq, num_m), dtype=torch.float32, device=q.device)
        k_scale = torch.empty((hkv, num_n), dtype=torch.float32, device=q.device)

        with torch.cuda.device(q.device):
            _quant_per_block_int8_kernel[(num_m, hq)](
                qv, q_int8, q_scale, valid, hq, D=dim, BLOCK_S=BLOCK_M,
                stride_xs=qv.stride(0), stride_xh=qv.stride(1),
                stride_qs=q_int8.stride(0), stride_qh=q_int8.stride(1),
                stride_sc_h=num_m, stride_sc_b=1,
                num_warps=4,
            )
            _quant_per_block_int8_kernel[(num_n, hkv)](
                kv_smooth, k_int8, k_scale, valid, hkv, D=dim, BLOCK_S=BLOCK_N,
                stride_xs=kv_smooth.stride(0), stride_xh=kv_smooth.stride(1),
                stride_qs=k_int8.stride(0), stride_qh=k_int8.stride(1),
                stride_sc_h=num_n, stride_sc_b=1,
                num_warps=4,
            )
            del qv, kv, kv_smooth

            sm_scale_log2e = (dim ** -0.5) * _LOG2E
            _sage_sink_attn_kernel[(num_m, hq)](
                q_int8,
                k_int8,
                vv,
                q_scale,
                k_scale,
                sinks_f,
                sink_shift,
                out[:valid],
                valid,
                hq,
                hkv,
                SM_SCALE_LOG2E=sm_scale_log2e,
                HAS_SHIFT=smooth_k,
                D=dim,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                USE_FP16_ACC=fp16_acc,
                num_warps=4,
                num_stages=2,
            )
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_sage_triton.add(q.device)
        log.warning("MAGI-2 Triton SageAttention unavailable on %s (%s), falling back to FA2", q.device, exc)
        return None


def sage_sink_attention_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    smooth_k: bool = True,
    pv_dtype: str = "fp16",
    reuse_query: bool = False,
) -> Optional[torch.Tensor]:
    """Official SageAttention2 CUDA kernels with exact MAGI-2 softmax sink via LSE."""
    if not q.is_cuda or torch.version.hip or (q.device, pv_dtype) in _failed_sage_cuda:
        return None
    lib = _get_sage_lib()
    if lib is None:
        return None
    major, minor = torch.cuda.get_device_capability(q.device)
    arch = major * 10 + minor
    if major < 8 or (major == 10 and minor >= 3):
        return None

    rows, hq, dim = q.shape
    if reuse_query and q.is_contiguous() and all(
        q.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
        for other in (k, v, sinks)
    ):
        out = q
    else:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if valid < rows:
        out[valid:].zero_()
    if valid == 0:
        return out

    qv = q[:valid].unsqueeze(0).contiguous()
    kv = k[:valid].unsqueeze(0).contiguous()
    vv = v[:valid].unsqueeze(0).contiguous()
    sm_scale = dim ** -0.5
    sinks_f = sinks.float()

    try:
        if pv_dtype == "fp8" and arch >= 89 and hasattr(lib, "sageattn_qk_int8_pv_fp8_cuda"):
            # On 720p sequences (>250k tokens), FP16 inner P@V accumulation can approach overflow on sm_120;
            # default directly to FP32 P@V accumulation at 720p and keep automatic nonfinite retry for 480p.
            pv_accum = "fp32" if valid > 250_000 else "fp32+fp16"
            values, lse = lib.sageattn_qk_int8_pv_fp8_cuda(
                qv, kv, vv,
                tensor_layout="NHD",
                is_causal=False,
                qk_quant_gran="per_thread",
                sm_scale=sm_scale,
                pv_accum_dtype=pv_accum,
                smooth_k=smooth_k,
                return_lse=True,
            )
            # Zero-sync FP32 SageFP8: skip blocking CPU-GPU isfinite syncs when pv_accum == "fp32"
            # unless explicitly requested via MAGI2_SAGE_CHECK_FP32=1 (avoids 40 blocking host syncs
            # + ~1 GiB temp allocs per step on 720p while keeping 2-tier nonfinite retry on fp32+fp16).
            check_fp32 = os.environ.get("MAGI2_SAGE_CHECK_FP32", "0") == "1"
            if pv_accum != "fp32" or check_fp32:
                if not (torch.isfinite(values).all() and torch.isfinite(lse).all()):
                    del values, lse
                    if pv_accum != "fp32":
                        log.warning(
                            "MAGI-2 sage_cuda_fp8 (%s) produced nonfinite output (valid=%d); retrying in fp32",
                            pv_accum,
                            valid,
                        )
                        values, lse = lib.sageattn_qk_int8_pv_fp8_cuda(
                            qv, kv, vv,
                            tensor_layout="NHD",
                            is_causal=False,
                            qk_quant_gran="per_thread",
                            sm_scale=sm_scale,
                            pv_accum_dtype="fp32",
                            smooth_k=smooth_k,
                            return_lse=True,
                        )
                    if pv_accum == "fp32" or not (torch.isfinite(values).all() and torch.isfinite(lse).all()):
                        log.warning(
                            "MAGI-2 sage_cuda_fp8 (fp32) produced nonfinite output (valid=%d); falling back to fa2",
                            valid,
                        )
                        del qv, kv, vv
                        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
        elif pv_dtype != "fp8" and hasattr(lib, "sageattn_qk_int8_pv_fp16_cuda"):
            accum = "fp16" if pv_dtype == "fp16_pure" else "fp16+fp32"
            values, lse = lib.sageattn_qk_int8_pv_fp16_cuda(
                qv, kv, vv,
                tensor_layout="NHD",
                is_causal=False,
                qk_quant_gran="per_thread",
                sm_scale=sm_scale,
                pv_accum_dtype=accum,
                smooth_k=smooth_k,
                smooth_v=False,
                return_lse=True,
            )
        else:
            return None
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_sage_cuda.add((q.device, pv_dtype))
        log.warning("MAGI-2 sageattention CUDA (%s) failed on %s (%s), falling back", pv_dtype, q.device, exc)
        return None

    val0 = values[0]
    lse0 = lse[0]
    if (
        triton is not None
        and val0.is_cuda
        and not torch.version.hip
        and val0.is_contiguous()
        and out[:valid].is_contiguous()
        and lse0.is_contiguous()
        and dim in (64, 128, 256)
    ):
        BLOCK_S = 64
        with torch.cuda.device(q.device):
            _apply_sink_lse_kernel[((valid + BLOCK_S - 1) // BLOCK_S, hq)](
                val0, lse0, sinks_f.contiguous(), out[:valid],
                valid, lse0.shape[1], Hq=hq, D=dim, BLOCK_S=BLOCK_S, num_warps=4,
            )
        return out
    norm = lse0[:, :valid].transpose(0, 1).float()
    mass = torch.sigmoid(norm - sinks_f[None, :])
    torch.mul(val0, mass[..., None], out=out[:valid])
    return out


def fa2_sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    reuse_query: bool = False,
    max_q_chunk: int = 32768,
) -> torch.Tensor:
    """Lossless FlashAttention-2 with MAGI-2 learned softmax sink and large query tiles."""
    rows, heads, dim = q.shape
    if reuse_query and q.is_contiguous() and all(
        q.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
        for other in (k, v, sinks)
    ):
        out = q
    else:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if valid < rows:
        out[valid:].zero_()
    if valid == 0:
        return out

    qv, kv, vv, sinks_f = q[:valid], k[:valid], v[:valid], sinks.float()
    op = getattr(torch.ops.aten, "_scaled_dot_product_flash_attention", None)
    if (
        op is not None
        and qv.is_cuda
        and qv.device not in _failed_fa2
        and qv.dtype in (torch.bfloat16, torch.float16)
        and dim % 8 == 0
        and dim <= 256
    ):
        try:
            tile_elems = 32 * 1024 * 1024
            chunk = min(valid, max_q_chunk, max(1024, tile_elems // (heads * dim)))
            key = kv.transpose(0, 1).unsqueeze(0)
            val = vv.transpose(0, 1).unsqueeze(0)
            for start in range(0, valid, chunk):
                stop = min(valid, start + chunk)
                sl = slice(start, stop)
                query = qv[sl].transpose(0, 1).unsqueeze(0)
                values, lse = op(query, key, val)[:2]
                norm = lse[0, :, : stop - start].transpose(0, 1)
                mass = torch.sigmoid(norm.float() - sinks_f)
                torch.mul(values[0].transpose(0, 1), mass[..., None], out=out[sl])
                del values, lse, norm, mass
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError) as exc:
            _failed_fa2.add(qv.device)
            log.warning("MAGI-2 FA2 sink attention unavailable on %s (%s), using PyTorch SDPA fallback", qv.device, exc)

    return _upstream_attention_with_sinks(q, k, v, sinks, valid, reuse_query=reuse_query)


@torch.no_grad()
def fast_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    backend: str = "fa2",
    reuse_query: bool = False,
) -> torch.Tensor:
    """Dispatch MAGI-2 attention with learned softmax sinks with rock-solid fallback chain."""
    if backend == "fa2":
        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
    if backend == "sage_triton":
        res = sage_sink_attention_triton(q, k, v, sinks, valid, smooth_k=True, fp16_acc=True, reuse_query=reuse_query)
        if res is not None:
            return res
        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
    if backend == "sage_triton_fp32":
        res = sage_sink_attention_triton(q, k, v, sinks, valid, smooth_k=True, fp16_acc=False, reuse_query=reuse_query)
        if res is not None:
            return res
        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
    if backend == "sage_cuda":
        res = sage_sink_attention_cuda(q, k, v, sinks, valid, smooth_k=True, pv_dtype="fp16", reuse_query=reuse_query)
        if res is not None:
            return res
        res = sage_sink_attention_triton(q, k, v, sinks, valid, smooth_k=True, fp16_acc=True, reuse_query=reuse_query)
        if res is not None:
            return res
        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
    if backend == "sage_cuda_fp16":
        res = sage_sink_attention_cuda(q, k, v, sinks, valid, smooth_k=True, pv_dtype="fp16_pure", reuse_query=reuse_query)
        if res is not None:
            return res
        res = sage_sink_attention_triton(q, k, v, sinks, valid, smooth_k=True, fp16_acc=True, reuse_query=reuse_query)
        if res is not None:
            return res
        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
    if backend == "sage_cuda_fp8":
        res = sage_sink_attention_cuda(q, k, v, sinks, valid, smooth_k=True, pv_dtype="fp8", reuse_query=reuse_query)
        if res is not None:
            return res
        res = sage_sink_attention_cuda(q, k, v, sinks, valid, smooth_k=True, pv_dtype="fp16", reuse_query=reuse_query)
        if res is not None:
            return res
        res = sage_sink_attention_triton(q, k, v, sinks, valid, smooth_k=True, fp16_acc=True, reuse_query=reuse_query)
        if res is not None:
            return res
        return fa2_sink_attention(q, k, v, sinks, valid, reuse_query=reuse_query)
    raise ValueError(f"Unknown attention backend: {backend!r}")
