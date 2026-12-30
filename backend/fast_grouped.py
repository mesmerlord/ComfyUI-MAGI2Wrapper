"""High-speed grouped expert GEMMs for MAGI-2 multi-GPU and fast single-GPU inference.

Features:
1. Ring-buffered pinned int32 staging pool eliminating per-chunk cudaHostAlloc churn.
2. L2-swizzled Triton grouped BF16 GEMM (`triton_v2`), cuBLAS (`cublas`), and FP16-accum (`fp16_fast`).
3. True W8A8 INT8xINT8 -> INT32 Tensor Core grouped GEMM (`int8_w8a8`) plus fused
   `swiglu7_quant_int8`, guarded automatically against Blackwell Ultra (sm_103).
Importing this module never initializes CUDA.
"""
from __future__ import annotations

import logging
from operator import index
from typing import Optional

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_v2 = set()
_failed_fp16 = set()
_failed_w8a8 = set()


def _supports_fast_int8_tc(device: torch.device) -> bool:
    """Ampere+ GPUs except Blackwell Ultra (sm_103 / B300) which cut INT8 Tensor Cores 24x."""
    if device.type != "cuda" or torch.version.hip:
        return False
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    if major == 10 and minor >= 3:
        return False
    return True


class _PinnedTileBuffer:
    """Ring-buffered pinned host staging for zero-cudaHostAlloc tile table uploads."""
    RING = 16

    def __init__(self, initial_tiles: int = 4096):
        self.cap = initial_tiles
        self.hosts = [
            torch.empty((initial_tiles, 3), dtype=torch.int32, device="cpu", pin_memory=True)
            for _ in range(self.RING)
        ]
        self.events: list[Optional[torch.cuda.Event]] = [None] * self.RING
        self.slot = 0

    def upload(self, tiles: list[tuple[int, int, int]], device: torch.device) -> torch.Tensor:
        n = len(tiles)
        if n > self.cap:
            for ev in self.events:
                if ev is not None:
                    ev.synchronize()
            new_cap = max(n, self.cap * 2)
            self.hosts = [
                torch.empty((new_cap, 3), dtype=torch.int32, device="cpu", pin_memory=True)
                for _ in range(self.RING)
            ]
            self.events = [None] * self.RING
            self.cap = new_cap

        s = self.slot
        self.slot = (s + 1) % self.RING
        ev = self.events[s]
        if ev is not None:
            ev.synchronize()
            self.events[s] = None

        src = torch.tensor(tiles, dtype=torch.int32, device="cpu")
        self.hosts[s][:n].copy_(src)
        dev_slice = torch.empty((n, 3), dtype=torch.int32, device=device)
        dev_slice.copy_(self.hosts[s][:n], non_blocking=True)
        self.events[s] = torch.cuda.current_stream(device).record_event()
        return dev_slice


_TILE_POOL: dict[int, _PinnedTileBuffer] = {}


def _get_tile_pool(device: torch.device) -> _PinnedTileBuffer:
    idx = device.index or 0
    pool = _TILE_POOL.get(idx)
    if pool is None:
        pool = _PinnedTileBuffer()
        _TILE_POOL[idx] = pool
    return pool


class FastGroups:
    """One routed row batch with reusable zero-alloc tile table upload."""

    def __init__(self, counts, *, bm: Optional[int] = None):
        self.counts = tuple(index(n) for n in counts)
        self.rows = sum(self.counts)
        if bm is not None:
            self.bm = bm
        else:
            avg = self.rows / max(1, sum(1 for c in self.counts if c > 0))
            if avg >= 128:
                self.bm = 128
            elif avg >= 48:
                self.bm = 64
            else:
                self.bm = 32
        self._table: Optional[torch.Tensor] = None
        self._table_bm: Optional[int] = None

    def device_table(self, device: torch.device, bm: Optional[int] = None) -> torch.Tensor:
        use_bm = bm or self.bm
        if self._table is not None and self._table_bm == use_bm and self._table.device == device:
            return self._table
        tiles = []
        offset = 0
        for i, count in enumerate(self.counts):
            if count:
                end = offset + count
                for start in range(offset, end, use_bm):
                    tiles.append((start, end, i))
                offset = end
        self._table = _get_tile_pool(device).upload(tiles, device)
        self._table_bm = use_bm
        return self._table


if triton is not None:
    @triton.jit
    def _grouped_bf16_v2_kernel(
        X, W, Y, Tiles, num_tiles,
        N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """L2-swizzled grouped BF16 GEMM (FP32 accumulate)."""
        pid = tl.program_id(0)
        n_blocks = N // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)

        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Y + row[:, None] * N + col[None, :], acc.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _grouped_fp16_fast_kernel(
        X, W, Y, Tiles, num_tiles,
        N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """L2-swizzled grouped FP16-accumulate GEMM."""
        pid = tl.program_id(0)
        n_blocks = N // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)

        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float16)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0).to(tl.float16)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK)).to(tl.float16)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float16)
        tl.store(Y + row[:, None] * N + col[None, :], acc.to(tl.bfloat16), mask=row[:, None] < end)

    @triton.jit
    def _quant_rows_int8_1pass_kernel(
        X_ptr, Q_ptr, S_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        """Single-pass per-row symmetric INT8 quant when K <= 2048."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(X_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(x * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(Q_ptr + row * K + offs, q, mask=mask)
        tl.store(S_ptr + row, scale)

    @triton.jit
    def _swiglu7_quant_int8_kernel(
        Pair_ptr, OutQ_ptr, OutS_ptr, M, D: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        """Fused MAGI-2 clamped SwiGLU + per-row INT8 quant in one register pass."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = Pair_ptr + row * (2 * D)
        gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base + D + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        v = tl.where(mask, v, 0.0)
        amax = tl.max(tl.abs(v))
        scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(v * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(OutQ_ptr + row * D + offs, q, mask=mask)
        tl.store(OutS_ptr + row, scale)

    @triton.jit
    def _quant_rows_int8_kernel(
        X_ptr, Q_ptr, S_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        """Dynamic per-row symmetric INT8 quantization for large K > 2048."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        amax = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x)))
        scale = tl.maximum(amax / 127.0, 1e-8)
        inv = 1.0 / scale
        tl.store(S_ptr + row, scale)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
            q = tl.clamp(tl.extra.cuda.libdevice.rint(x * inv), -127.0, 127.0).to(tl.int8)
            tl.store(Q_ptr + row * K + offs, q, mask=offs < K)

    @triton.jit
    def _grouped_w8a8_int8_kernel(
        Xq, Xs, Wq, Ws, Y, Tiles, num_tiles,
        N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """True W8A8 INT8xINT8 -> INT32 Tensor Core grouped GEMM."""
        pid = tl.program_id(0)
        n_blocks = N // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)

        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = Wq + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.int32)
        for t in range(0, K // BK):
            a = tl.load(Xq + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
        xs = tl.load(Xs + row, mask=row < end, other=0.0)
        ws = tl.load(Ws + expert * N + col)
        out = acc.to(tl.float32) * (xs[:, None] * ws[None, :])
        tl.store(Y + row[:, None] * N + col[None, :], out.to(tl.bfloat16), mask=row[:, None] < end)


def _cublas_grouped_bf16(x: torch.Tensor, w: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
    out = x.new_empty((x.shape[0], w.shape[1]))
    start = 0
    for i, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end], w[i].T, out=out[start:end])
            start = end
    return out


def _cublas_grouped_fp16_fast(x: torch.Tensor, w: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
    prev = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    try:
        xf = x.to(torch.float16)
        wf = w.to(torch.float16)
        out_f = torch.empty((x.shape[0], w.shape[1]), dtype=torch.float16, device=x.device)
        start = 0
        for i, count in enumerate(counts):
            if count:
                end = start + count
                torch.mm(xf[start:end], wf[i].T, out=out_f[start:end])
                start = end
        return out_f.to(x.dtype)
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev


def fast_grouped_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    groups: FastGroups,
    *,
    backend: str = "triton_v2",
) -> torch.Tensor:
    """Dispatch BF16/FP16 grouped expert GEMM to the selected backend."""
    if not x.shape[0]:
        return x.new_empty((0, w.shape[1]))
    if backend == "cublas" or not x.is_cuda:
        return _cublas_grouped_bf16(x, w, groups.counts)
    if backend == "fp16_fast":
        return _cublas_grouped_fp16_fast(x, w, groups.counts)

    _, n, k = w.shape
    can_triton = (
        triton is not None
        and x.is_cuda
        and not torch.version.hip
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and n > 0 and n % 128 == 0 and k % 64 == 0
        and max(x.numel(), w.numel(), x.shape[0] * n) < 2**31
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )

    if backend == "triton_fp16" and can_triton and x.device not in _failed_fp16:
        try:
            bm = min(groups.bm, 64) if n >= 2048 else groups.bm
            bn, bk = 128, 64
            with torch.cuda.device(x.device):
                tab = groups.device_table(x.device, bm=bm)
                out = x.new_empty((x.shape[0], n))
                _grouped_fp16_fast_kernel[(len(tab) * (n // bn),)](
                    x, w, out, tab, len(tab), n, k, bm, bn, bk, 8,
                    num_warps=4, num_stages=3,
                )
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_fp16.add(x.device)
            log.warning("triton_fp16 grouped GEMM failed on %s (%s), falling back", x.device, exc)

    if can_triton and x.device not in _failed_v2:
        try:
            bm = 64 if groups.bm >= 64 else 32
            bn, bk = 128, 64
            with torch.cuda.device(x.device):
                tab = groups.device_table(x.device, bm=bm)
                out = x.new_empty((x.shape[0], n))
                _grouped_bf16_v2_kernel[(len(tab) * (n // bn),)](
                    x, w, out, tab, len(tab), n, k, bm, bn, bk, 8,
                    num_warps=4, num_stages=3,
                )
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_v2.add(x.device)
            log.warning("triton_v2 grouped GEMM failed on %s (%s), falling back to cuBLAS", x.device, exc)

    return _cublas_grouped_bf16(x, w, groups.counts)


def swiglu7_quant_int8(pair: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused SwiGLU7 + per-row symmetric INT8 quantization for W8A8 MoE down-projection."""
    if (
        triton is None
        or not pair.is_cuda
        or pair.device in _failed_w8a8
        or pair.dtype != torch.bfloat16
        or pair.ndim != 2
        or not pair.is_contiguous()
        or pair.shape[1] % 2 != 0
        or not _supports_fast_int8_tc(pair.device)
    ):
        return None
    m_rows, two_d = pair.shape
    d = two_d // 2
    if d > 2048 or not m_rows:
        return None
    try:
        block_d = triton.next_power_of_2(d)
        with torch.cuda.device(pair.device):
            out_q = torch.empty((m_rows, d), dtype=torch.int8, device=pair.device)
            out_s = torch.empty((m_rows,), dtype=torch.float32, device=pair.device)
            _swiglu7_quant_int8_kernel[(m_rows,)](
                pair, out_q, out_s, m_rows, D=d, BLOCK_D=block_d,
                num_warps=8 if block_d >= 2048 else 4,
            )
        return out_q, out_s
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_w8a8.add(pair.device)
        log.warning("swiglu7_quant_int8 failed on %s: %s", pair.device, exc)
        return None


def fast_grouped_mm_int8_w8a8_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    wscale: torch.Tensor,
    groups: FastGroups,
) -> Optional[torch.Tensor]:
    """True W8A8 INT8xINT8 grouped GEMM taking pre-quantized (xq [M, K] int8, xs [M] fp32)."""
    if (
        triton is None
        or not xq.is_cuda
        or xq.device in _failed_w8a8
        or xq.dtype != torch.int8
        or wq.dtype != torch.int8
        or wscale.dtype != torch.float32
        or not xq.is_contiguous()
        or not wq.is_contiguous()
        or not _supports_fast_int8_tc(xq.device)
    ):
        return None
    _, n, k = wq.shape
    if n % 64 != 0 or k % 64 != 0 or not xq.shape[0]:
        return None
    try:
        m_rows = xq.shape[0]
        cc_major = torch.cuda.get_device_capability(xq.device)[0]
        if cc_major >= 12 and n % 128 == 0 and groups.bm >= 64:
            # Blackwell sm_120 auto-tuned optimum: BM=128, BN=128, BK=64 (+25% MoE TFLOPS on RTX 5090/PRO 6000)
            bm = 128
            bn = 128
        elif n <= 512:
            bm = 128 if groups.bm >= 64 else 64
            bn = 64
        else:
            bm = 64 if groups.bm >= 64 else 32
            bn = 128
        bk = 64
        with torch.cuda.device(xq.device):
            tab = groups.device_table(xq.device, bm=bm)
            out = torch.empty((m_rows, n), dtype=torch.bfloat16, device=xq.device)
            _grouped_w8a8_int8_kernel[(len(tab) * (n // bn),)](
                xq, xs, wq, wscale.reshape(-1), out, tab, len(tab), n, k, bm, bn, bk, 8,
                num_warps=4, num_stages=3,
            )
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_w8a8.add(xq.device)
        log.warning("W8A8 INT8 prequant grouped GEMM failed on %s (%s), falling back", xq.device, exc)
        return None


def fast_grouped_mm_int8_w8a8(
    x: torch.Tensor,
    wq: torch.Tensor,
    wscale: torch.Tensor,
    groups: FastGroups,
) -> Optional[torch.Tensor]:
    """True W8A8 INT8xINT8 Tensor Core grouped GEMM for NVFP4->INT8 and INT8-ConvRot."""
    if (
        triton is None
        or not x.is_cuda
        or x.device in _failed_w8a8
        or wq.dtype != torch.int8
        or wscale.dtype != torch.float32
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not wq.is_contiguous()
        or not _supports_fast_int8_tc(x.device)
    ):
        return None
    _, n, k = wq.shape
    if n % 64 != 0 or k % 64 != 0 or not x.shape[0]:
        return None
    try:
        m_rows = x.shape[0]
        xq = torch.empty_like(x, dtype=torch.int8)
        xs = torch.empty((m_rows,), dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            if k <= 2048:
                bk_q = triton.next_power_of_2(k)
                _quant_rows_int8_1pass_kernel[(m_rows,)](
                    x, xq, xs, m_rows, K=k, BLOCK_K=bk_q, num_warps=8 if bk_q >= 2048 else 4
                )
            else:
                _quant_rows_int8_kernel[(m_rows,)](
                    x, xq, xs, m_rows, K=k, BLOCK_K=1024, num_warps=4
                )
        return fast_grouped_mm_int8_w8a8_prequant(xq, xs, wq, wscale, groups)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed_w8a8.add(x.device)
        log.warning("W8A8 INT8 grouped GEMM failed on %s (%s), falling back", x.device, exc)
        return None


def fast_linear(x: torch.Tensor, w: torch.Tensor, *, fp16_fast: bool = False) -> torch.Tensor:
    """Dense linear projection with optional FP16-accumulate fast path."""
    if not fp16_fast or not x.is_cuda or x.dtype != torch.bfloat16:
        return torch.nn.functional.linear(x, w)
    prev = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    try:
        return torch.nn.functional.linear(x.to(torch.float16), w.to(torch.float16)).to(x.dtype)
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev
