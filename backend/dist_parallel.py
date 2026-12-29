"""Distributed communication primitives for MAGI-2 SP + Ulysses + Multi-Head MoE EP.

Supports world_size in {1, 2, 4, 8} (divisors of num_heads_kv=8 and moe.num_heads=16).
Key design choices:
- Sequence Parallel (SP) over tokens shrinks activation memory and dense/mHC FLOPs by Wx.
- Fused-QKV Ulysses All-to-All for GQA attention shrinks per-GPU comm volume as O(S/W).
- Multi-Head MoE Head Parallelism (EP): each rank owns 16/W independent MoE heads and ONLY
  loads, caches, and streams 1/W of the 464B routed expert weights.
- Single-stream NCCL collectives with non-aliasing packed INT8+FP32-scale Triton All-to-All.
- Pooled GPU slabs avoid PyTorch caching-allocator fragmentation across 40 layers x 16 steps.
Importing this module never initializes CUDA.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _libdevice
except (ImportError, OSError, RuntimeError):
    triton = None

if triton is not None:
    @triton.jit
    def _comm_pack_int8_kernel(X_ptr, Pack_ptr, N_ROWS, D: tl.constexpr, STRIDE: tl.constexpr, BLOCK_D: tl.constexpr):
        """Fused per-row INT8 quantize + pack into [N_ROWS, D + 4] uint8 (D int8 bytes + 4-byte fp32 scale)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N_ROWS:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax / 127.0, 1e-12)
        q = tl.clamp(_libdevice.rint(x * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        base = Pack_ptr + row * STRIDE
        tl.store(base + offs, q.to(tl.uint8, bitcast=True), mask=mask)
        u = scale.to(tl.uint32, bitcast=True)
        tl.store(base + D + 0, (u & 0xFF).to(tl.uint8))
        tl.store(base + D + 1, ((u >> 8) & 0xFF).to(tl.uint8))
        tl.store(base + D + 2, ((u >> 16) & 0xFF).to(tl.uint8))
        tl.store(base + D + 3, ((u >> 24) & 0xFF).to(tl.uint8))

    @triton.jit
    def _comm_unpack_int8_kernel(Pack_ptr, Y_ptr, N_ROWS, D: tl.constexpr, STRIDE: tl.constexpr, BLOCK_D: tl.constexpr):
        """Fused unpack + dequantize from [N_ROWS, D + 4] uint8 back to Y_ptr [N_ROWS, D]."""
        row = tl.program_id(0).to(tl.int64)
        if row >= N_ROWS:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = Pack_ptr + row * STRIDE
        q = tl.load(base + offs, mask=mask, other=0).to(tl.int8, bitcast=True).to(tl.float32)
        b0 = tl.load(base + D + 0).to(tl.uint32)
        b1 = tl.load(base + D + 1).to(tl.uint32)
        b2 = tl.load(base + D + 2).to(tl.uint32)
        b3 = tl.load(base + D + 3).to(tl.uint32)
        scale = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.float32, bitcast=True)
        tl.store(Y_ptr + row * D + offs, (q * scale).to(Y_ptr.dtype.element_ty), mask=mask)


class DistContext:
    """Process-group context and low-overhead collective helpers for one rank."""

    def __init__(
        self,
        world_size: int = 1,
        rank: int = 0,
        local_rank: int = 0,
        device: Optional[torch.device] = None,
        group=None,
        quant_comm: str = "none",
    ) -> None:
        if world_size not in (1, 2, 4, 8):
            raise ValueError(f"MAGI-2 world_size must divide 8 (1, 2, 4, 8), got {world_size}")
        if quant_comm not in ("none", "int8"):
            raise ValueError(f"Unsupported quant_comm={quant_comm!r}, expected 'none' or 'int8'")
        self.world_size = world_size
        self.rank = rank
        self.local_rank = local_rank
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.group = group
        self.quant_comm = quant_comm
        self._bufs: dict[str, torch.Tensor] = {}
        self.comm_stream: Optional[torch.cuda.Stream] = None
        self.copy_stream: Optional[torch.cuda.Stream] = None
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self.comm_stream = torch.cuda.Stream(device=self.device)
                self.copy_stream = torch.cuda.Stream(device=self.device)

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    def barrier(self) -> None:
        if self.is_distributed:
            dist.barrier(group=self.group)

    def row_range(self, total_rows: int) -> tuple[int, int]:
        if total_rows % self.world_size:
            raise ValueError(f"total_rows ({total_rows}) must be divisible by world_size ({self.world_size})")
        chunk = total_rows // self.world_size
        return self.rank * chunk, (self.rank + 1) * chunk

    def _get_buf(self, key: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if key.endswith("_send"):
            slot = "shared_send"
        elif key.endswith("_recv"):
            slot = "shared_recv"
        elif key.endswith("_out"):
            slot = "shared_out"
        else:
            slot = key
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * torch.tensor([], dtype=dtype).element_size()
        slab = self._bufs.get(slot)
        if slab is None or slab.numel() < nbytes:
            slab = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
            self._bufs[slot] = slab
        return slab[:nbytes].view(dtype).view(shape)

    def clear_buffers(self) -> None:
        self._bufs.clear()

    def _a2a(self, send_buf: torch.Tensor, recv_buf: torch.Tensor) -> None:
        """All-to-all of equal splits along dim 0, with single-collective packed INT8 option."""
        ws = self.world_size
        if self.quant_comm == "none" or send_buf.dtype not in (torch.bfloat16, torch.float16):
            dist.all_to_all_single(recv_buf, send_buf, group=self.group)
            return

        orig_shape = send_buf.shape
        orig_dtype = send_buf.dtype
        d = orig_shape[-1]
        flat = send_buf.reshape(ws, -1, d)
        rows_per_peer = flat.shape[1]
        total_rows = ws * rows_per_peer

        if triton is not None and send_buf.is_cuda and not torch.version.hip and d <= 2048:
            stride = d + 4
            p_send = self._get_buf("a2a_pack_s", (ws, rows_per_peer, stride), torch.uint8)
            p_recv = self._get_buf("a2a_pack_r", (ws, rows_per_peer, stride), torch.uint8)
            block_d = triton.next_power_of_2(d)
            with torch.cuda.device(self.device):
                _comm_pack_int8_kernel[(total_rows,)](
                    flat, p_send, total_rows, D=d, STRIDE=stride, BLOCK_D=block_d, num_warps=4
                )
            dist.all_to_all_single(p_recv, p_send, group=self.group)
            with torch.cuda.device(self.device):
                _comm_unpack_int8_kernel[(total_rows,)](
                    p_recv, recv_buf.reshape(total_rows, d), total_rows, D=d, STRIDE=stride, BLOCK_D=block_d, num_warps=4
                )
            return

        q_send = self._get_buf("a2a_q_s", (ws, rows_per_peer, d), torch.int8)
        q_recv = self._get_buf("a2a_q_r", (ws, rows_per_peer, d), torch.int8)
        s_send = self._get_buf("a2a_s_s", (ws, rows_per_peer), torch.float32)
        s_recv = self._get_buf("a2a_s_r", (ws, rows_per_peer), torch.float32)
        amax = flat.abs().amax(dim=-1, keepdim=True).float().clamp_(min=1e-12)
        s_send.copy_((amax / 127.0).squeeze(-1))
        q_send.copy_((flat.float() * (127.0 / amax)).round_().clamp_(-127, 127).to(torch.int8))
        dist.all_to_all_single(q_recv, q_send, group=self.group)
        dist.all_to_all_single(s_recv, s_send, group=self.group)
        recv_buf.reshape(ws, rows_per_peer, d).copy_(
            q_recv.to(torch.float32).mul_(s_recv.unsqueeze(-1)).to(orig_dtype)
        )

    def seq_to_head(self, x: torch.Tensor, *, buf_tag: str = "s2h") -> torch.Tensor:
        """[S_local, H, D] -> [S_total, H // W, D]."""
        if self.world_size == 1:
            return x
        ws = self.world_size
        s_local, h, d = x.shape
        if h % ws:
            raise ValueError(f"Heads {h} not divisible by world_size {ws}")
        h_local = h // ws
        send_buf = self._get_buf(f"{buf_tag}_send", (ws, s_local, h_local, d), x.dtype)
        recv_buf = self._get_buf(f"{buf_tag}_recv", (ws, s_local, h_local, d), x.dtype)
        send_buf.copy_(x.view(s_local, ws, h_local, d).transpose(0, 1))
        self._a2a(send_buf, recv_buf)
        return recv_buf.view(ws * s_local, h_local, d)

    def head_to_seq(self, x: torch.Tensor, *, buf_tag: str = "h2s") -> torch.Tensor:
        """[S_total, H // W, D] -> [S_local, H, D]."""
        if self.world_size == 1:
            return x
        ws = self.world_size
        s_total, h_local, d = x.shape
        s_local = s_total // ws
        send_buf = x.contiguous().view(ws, s_local, h_local, d)
        recv_buf = self._get_buf(f"{buf_tag}_recv", (ws, s_local, h_local, d), x.dtype)
        self._a2a(send_buf, recv_buf)
        out = self._get_buf(f"{buf_tag}_out", (s_local, ws * h_local, d), x.dtype)
        out.copy_(recv_buf.transpose(0, 1).reshape(s_local, ws * h_local, d))
        return out

    def seq_to_head_qkv(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused single-collective Ulysses All-to-All for Q, K, V."""
        if self.world_size == 1:
            return q, k, v
        ws = self.world_size
        s_local, hq, d = q.shape
        hkv = k.shape[1]
        hq_w = hq // ws
        hkv_w = hkv // ws
        htot_w = hq_w + 2 * hkv_w

        send_buf = self._get_buf("qkv_send", (ws, s_local, htot_w, d), q.dtype)
        recv_buf = self._get_buf("qkv_recv", (ws, s_local, htot_w, d), q.dtype)

        send_buf[:, :, :hq_w, :].copy_(q.view(s_local, ws, hq_w, d).transpose(0, 1))
        send_buf[:, :, hq_w : hq_w + hkv_w, :].copy_(k.view(s_local, ws, hkv_w, d).transpose(0, 1))
        send_buf[:, :, hq_w + hkv_w :, :].copy_(v.view(s_local, ws, hkv_w, d).transpose(0, 1))

        self._a2a(send_buf, recv_buf)

        flat = recv_buf.view(ws * s_local, htot_w, d)
        q_out = self._get_buf("q_full", (ws * s_local, hq_w, d), q.dtype)
        k_out = self._get_buf("k_full", (ws * s_local, hkv_w, d), q.dtype)
        v_out = self._get_buf("v_full", (ws * s_local, hkv_w, d), q.dtype)
        q_out.copy_(flat[:, :hq_w, :])
        k_out.copy_(flat[:, hq_w : hq_w + hkv_w, :])
        v_out.copy_(flat[:, hq_w + hkv_w :, :])
        return q_out, k_out, v_out

    def gather_rows(self, x_local: torch.Tensor) -> torch.Tensor:
        """[S_local, C] -> [S_total, C] across all ranks."""
        if self.world_size == 1:
            return x_local
        ws = self.world_size
        x_c = x_local.contiguous()
        out = torch.empty((ws * x_c.shape[0], *x_c.shape[1:]), dtype=x_c.dtype, device=x_c.device)
        dist.all_gather_into_tensor(out, x_c, group=self.group)
        return out
