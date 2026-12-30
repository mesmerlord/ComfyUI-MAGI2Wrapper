"""Multi-GPU StreamingTransformer and Euler sampler for MAGI-2 (SP + Ulysses + Multi-Head MoE EP).

Supports world_size W in {1, 2, 4, 8} across CUDA (NCCL) and CPU (Gloo, for tests).
Format-agnostic across NVFP4, INT8-ConvRot, W4A8-ConvRot, INT4-ConvRot, and BF16.
Importing this module never initializes CUDA.
"""
from __future__ import annotations

from contextlib import nullcontext
import logging
import math
import time
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import magi2 as m
from .dense_overlay import DenseOverlay
from .data_proxy import (
    References,
    _coords,
    get_coords,
    sinusoidal_embedding_1d,
    to_4axis,
    tokens,
)
from .dist_parallel import DistContext
from .fast_attention import fast_attention_with_sinks
from .fast_grouped import (
    FastGroups,
    fast_grouped_mm,
    fast_grouped_mm_int8_w8a8,
    fast_grouped_mm_int8_w8a8_prequant,
    fast_linear,
    swiglu7_quant_int8,
)
from .fast_ops import mhc_post_inplace, mhc_pre_fused, weighted_scatter_add
from .grouped import (
    can_use_int8_grouped_mm,
    can_use_triton_swiglu,
    grouped_mm_int8,
    swiglu7,
    swiglu7_rotate,
)
from .magi2_config import ModelConfig
from .nvfp4_int8 import unpack_nvfp4_to_int8
from .swiglu535 import (
    fused_swiglu53_gate_up_swiglu,
    fused_swiglu53_gate_up_swiglu_prequant,
    rotate256_quant_int8,
    should_use_fused_gate_up,
    swiglu7_rot256_quant_int8,
    unpack_lm5_bp_to_int8,
    unpack_swiglu53_to_int8,
)
from .w4a8_int8 import unpack_asym_w4a8_to_int8
from .sampler import _noise, _storage_bytes, lengths
from .sharded_weights import (
    LayerMoEPrefetcher,
    ShardedHostCache,
    ShardedMatrix,
    rank_uncached_file_ranges,
)
from .stream import _expert_chunks, _slice_bank, chunks, config as load_magi2_config
from .weights import (
    BankReader,
    PinnedStaging,
    ShardWarmer,
    Swap,
    _EVICT_RESERVE_BYTES,
    _GIB,
    _readahead_capacity,
    inspect_checkpoint,
    readahead_workers,
    rotate,
    supports_readahead,
    unpack,
)

log = logging.getLogger(__name__)


class ShardedProjector(torch.nn.Module):
    def __init__(self, source, matrix: ShardedMatrix):
        super().__init__()
        self.matrix = matrix
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def weight_for(self, kind: int, device: torch.device) -> torch.Tensor:
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        return self.matrix.materialize(i * d, (i + 1) * d, device)

    def forward(self, x: torch.Tensor, step: int, *, rotated: bool = False, fp16_fast: bool = False) -> torch.Tensor:
        weight = self.weight_for(0, x.device)
        out = x.new_empty(len(x), self.out_features)
        need_rotate = self.matrix.rotated and not rotated
        for src, dst in zip(x.split(step), out.split(step)):
            inp = rotate(src) if need_rotate else src
            dst.copy_(fast_linear(inp, weight, fp16_fast=fp16_fast))
        return out


def _load_sharded(
    handle,
    module: torch.nn.Module,
    prefix: str,
    device: torch.device,
    dist_ctx: DistContext,
    cache: Optional[ShardedHostCache] = None,
    *,
    source: Optional[Path] = None,
):
    """Install small tensors on device and build rank-sharded Matrix views for large projections & MoE banks."""
    ws, rank = dist_ctx.world_size, dist_ctx.rank

    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = ShardedMatrix(handle, prefix + name + ".weight", old.weight.shape, cache)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, ShardedProjector(old, matrix))

    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            total_e = param.shape[0]
            if total_e % ws:
                raise ValueError(f"Expert bank size {total_e} not divisible by world_size {ws}")
            local_e = total_e // ws
            eslice = (rank * local_e, (rank + 1) * local_e) if ws > 1 else None
            setattr(
                obj,
                "source_" + attr,
                ShardedMatrix(handle, prefix + name, param.shape, cache, source=source, expert_slice=eslice),
            )
            delattr(obj, attr)
            continue
        v = handle.get_tensor(prefix + name)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(
    x: torch.Tensor,
    gate_up: ShardedProjector,
    down: ShardedProjector,
    sizes: list[int],
    options: Swap,
    add_to: Optional[torch.Tensor] = None,
    *,
    rotated: bool = False,
    fp16_fast: bool = False,
) -> torch.Tensor:
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    need_rotate = g.rotated and not rotated
    fuse_int8_rot = p.rotated and options.fast_grouped_mm
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        n, d = gate_up.out_features, down.out_features
        left = g.materialize(i * n, (i + 1) * n, x.device)
        right = p.materialize(i * d, (i + 1) * d, x.device)
        for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
            pair = fast_linear(rotate(a) if need_rotate else a, left, fp16_fast=fp16_fast)
            if fuse_int8_rot:
                projected = swiglu7_rotate(pair, fast=True)
                del pair
            else:
                h = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                projected = rotate(h) if p.rotated else h
                del h
            out_chunk = fast_linear(projected, right, fp16_fast=fp16_fast)
            if add_to is None:
                b.copy_(out_chunk)
            else:
                b.add_(out_chunk)
            del projected, out_chunk
        del left, right
    return result


def _run_expert_batch_fast(
    head: torch.Tensor,
    tokens_idx: torch.Tensor,
    weights: torch.Tensor,
    begin: int,
    end: int,
    lengths_batch: list[int],
    gs: list[torch.Tensor],
    ds: list[torch.Tensor],
    gate: ShardedMatrix,
    down: ShardedMatrix,
    options: Swap,
    limit: int,
    acc: torch.Tensor,
    gemm_backend: str,
    *,
    head_q: Optional[torch.Tensor] = None,
    head_s: Optional[torch.Tensor] = None,
) -> None:
    idx = tokens_idx[begin:end]
    use_int8_w8a8 = gemm_backend == "int8_w8a8"
    fuse_gate = (
        gate.fmt == "int8_tensorwise"
        and options.fast_grouped_mm
        and can_use_int8_grouped_mm(head.device, gs)
    )
    fuse_down = (
        down.fmt == "int8_tensorwise"
        and options.fast_grouped_mm
        and can_use_int8_grouped_mm(head.device, ds)
    )
    fuse_rot = down.rotated and options.fast_grouped_mm

    for lo, hi, offset, count, sizes in _expert_chunks(lengths_batch, limit):
        gs_sub = _slice_bank(gate.fmt, gs, lo, hi)
        ds_sub = _slice_bank(down.fmt, ds, lo, hi)

        # Dedicated adaptive SwiGLU-535 path: fused 5+3+SwiGLU7+Rot256Q (default) or
        # 2-step zero-float LUT unpack + W8A8 + fused SwiGLU7+Rot256Q (when MAGI2_SWIGLU535_MODE=2step).
        # When (head_q, head_s) are pre-quantized once per head via rotate256_quant_int8,
        # gather INT8 directly (0.5x gather bytes, 0x redundant per-token quantization).
        if (
            use_int8_w8a8
            and gate.fmt == "swiglu_53_convrot"
            and down.fmt == "lm5_bp_convrot"
            and head.is_cuda
        ):
            wg_i8 = None
            wd_i8 = None
            for sub in range(0, count, limit):
                start = offset + sub
                stop = min(start + limit, offset + count)
                take = idx[start:stop]
                grp = FastGroups(sizes if sizes is not None else (stop - start,))

                if head_q is not None:
                    xq = head_q.index_select(0, take)
                    xs = head_s.index_select(0, take)
                    inp = None
                else:
                    xq = xs = None
                    inp = head.index_select(0, take)

                preq = None
                args_fb = None
                if should_use_fused_gate_up(grp):
                    hidden = (
                        fused_swiglu53_gate_up_swiglu_prequant(xq, xs, gs_sub, grp)
                        if xq is not None
                        else fused_swiglu53_gate_up_swiglu(inp, gs_sub, grp)
                    )
                    if hidden is not None:
                        xq = xs = inp = None
                        preq = rotate256_quant_int8(hidden)
                        if preq is None:
                            args_fb = rotate(hidden) if down.rotated else hidden
                        del hidden
                if preq is None and args_fb is None:
                    if wg_i8 is None:
                        wg_i8 = unpack_swiglu53_to_int8(gs_sub)
                    if wg_i8 is not None:
                        pair = (
                            fast_grouped_mm_int8_w8a8_prequant(xq, xs, wg_i8[0], wg_i8[1], grp)
                            if xq is not None
                            else fast_grouped_mm_int8_w8a8(inp, wg_i8[0], wg_i8[1], grp)
                        )
                    else:
                        pair = None
                    if pair is None:
                        if inp is None:
                            inp = rotate(head.index_select(0, take)) if gate.rotated else head.index_select(0, take)
                        wg_bf = unpack(gate.fmt, gs_sub)
                        pair = fast_grouped_mm(inp, wg_bf, grp, backend="cublas")
                        del wg_bf
                    xq = xs = inp = None
                    if stop == offset + count:
                        wg_i8 = None
                    preq = swiglu7_rot256_quant_int8(pair)
                    if preq is None:
                        args_fb = (
                            swiglu7_rotate(pair, fast=True)
                            if fuse_rot
                            else rotate(swiglu7(pair, fast=options.fast_grouped_mm))
                        )
                    del pair

                if wd_i8 is None:
                    wd_i8 = unpack_lm5_bp_to_int8(ds_sub)
                y = None
                if wd_i8 is not None:
                    if preq is not None:
                        y = fast_grouped_mm_int8_w8a8_prequant(preq[0], preq[1], wd_i8[0], wd_i8[1], grp)
                    else:
                        y = fast_grouped_mm_int8_w8a8(args_fb, wd_i8[0], wd_i8[1], grp)
                if y is None:
                    if args_fb is None:
                        args_fb = preq[0].float().mul_(preq[1][:, None]).to(torch.bfloat16)
                    wd_bf = unpack(down.fmt, ds_sub)
                    y = fast_grouped_mm(args_fb, wd_bf, grp, backend="cublas")
                    del wd_bf

                scale = weights[begin + start : begin + stop]
                weighted_scatter_add(acc, take, y, scale, fast=options.fast_grouped_mm)
                del preq, args_fb, y
            wg_i8 = wd_i8 = None
            continue

        wg = wg_i8 = None
        if not fuse_gate:
            if use_int8_w8a8 and gate.fmt == "asym_w4a8_int8":
                wg_i8 = unpack_asym_w4a8_to_int8(gs_sub)
            elif use_int8_w8a8 and gate.fmt == "swiglu_53_convrot":
                wg_i8 = unpack_swiglu53_to_int8(gs_sub)
            elif use_int8_w8a8 and gate.fmt == "nvfp4":
                wg_i8 = unpack_nvfp4_to_int8(gs_sub)
            if wg_i8 is None:
                wg = unpack(gate.fmt, gs_sub)
        wd = wd_i8 = None
        for sub in range(0, count, limit):
            start = offset + sub
            stop = min(start + limit, offset + count)
            take = idx[start:stop]
            grp = FastGroups(sizes if sizes is not None else (stop - start,))

            if head_q is not None and (fuse_gate or wg_i8 is not None):
                xq = head_q.index_select(0, take)
                xs = head_s.index_select(0, take)
                inp = None
            else:
                xq = xs = None
                if head_q is not None:
                    inp = rotate(head.index_select(0, take)) if gate.rotated else head.index_select(0, take)
                else:
                    inp = head.index_select(0, take)

            if fuse_gate:
                pair = None
                if use_int8_w8a8:
                    pair = (
                        fast_grouped_mm_int8_w8a8_prequant(xq, xs, gs_sub[0], gs_sub[1], grp)
                        if xq is not None
                        else fast_grouped_mm_int8_w8a8(inp, gs_sub[0], gs_sub[1], grp)
                    )
                if pair is None:
                    if inp is None:
                        inp = rotate(head.index_select(0, take)) if gate.rotated else head.index_select(0, take)
                    pair = grouped_mm_int8(inp, gs_sub[0], gs_sub[1], grp.counts, fast=True)
            elif wg_i8 is not None:
                pair = (
                    fast_grouped_mm_int8_w8a8_prequant(xq, xs, wg_i8[0], wg_i8[1], grp)
                    if xq is not None
                    else fast_grouped_mm_int8_w8a8(inp, wg_i8[0], wg_i8[1], grp)
                )
                if pair is None:
                    if inp is None:
                        inp = rotate(head.index_select(0, take)) if gate.rotated else head.index_select(0, take)
                    wg = unpack(gate.fmt, gs_sub)
                    pair = fast_grouped_mm(inp, wg, grp, backend="cublas")
            else:
                pair = fast_grouped_mm(inp, wg, grp, backend=gemm_backend)
            xq = xs = inp = None
            if stop == offset + count:
                wg = wg_i8 = None

            args = None
            preq = None
            if use_int8_w8a8 and (fuse_down or down.fmt in ("nvfp4", "asym_w4a8_int8", "lm5_bp_convrot")):
                preq = swiglu7_rot256_quant_int8(pair) if down.rotated else swiglu7_quant_int8(pair)
            if preq is None:
                if fuse_rot:
                    args = swiglu7_rotate(pair, fast=True)
                else:
                    hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                    args = rotate(hidden) if down.rotated else hidden
                    del hidden
            del pair

            if fuse_down:
                y = None
                if use_int8_w8a8:
                    if preq is not None:
                        y = fast_grouped_mm_int8_w8a8_prequant(preq[0], preq[1], ds_sub[0], ds_sub[1], grp)
                    else:
                        y = fast_grouped_mm_int8_w8a8(args, ds_sub[0], ds_sub[1], grp)
                if y is None:
                    if args is None:
                        args = preq[0].float().mul_(preq[1][:, None]).to(torch.bfloat16)
                    y = grouped_mm_int8(args, ds_sub[0], ds_sub[1], grp.counts, fast=True)
            else:
                if use_int8_w8a8 and down.fmt in ("nvfp4", "asym_w4a8_int8", "lm5_bp_convrot"):
                    if wd_i8 is None:
                        if down.fmt == "asym_w4a8_int8":
                            wd_i8 = unpack_asym_w4a8_to_int8(ds_sub)
                        elif down.fmt == "lm5_bp_convrot":
                            wd_i8 = unpack_lm5_bp_to_int8(ds_sub)
                        else:
                            wd_i8 = unpack_nvfp4_to_int8(ds_sub)
                    if wd_i8 is not None:
                        if preq is not None:
                            y = fast_grouped_mm_int8_w8a8_prequant(preq[0], preq[1], wd_i8[0], wd_i8[1], grp)
                        else:
                            y = fast_grouped_mm_int8_w8a8(args, wd_i8[0], wd_i8[1], grp)
                    else:
                        y = None
                    if y is None:
                        if args is None:
                            args = preq[0].float().mul_(preq[1][:, None]).to(torch.bfloat16)
                        if wd is None:
                            wd = unpack(down.fmt, ds_sub)
                        y = fast_grouped_mm(args, wd, grp, backend="cublas")
                else:
                    if wd is None:
                        wd = unpack(down.fmt, ds_sub)
                    y = fast_grouped_mm(args, wd, grp, backend=gemm_backend)

            scale = weights[begin + start : begin + stop]
            weighted_scatter_add(acc, take, y, scale, fast=options.fast_grouped_mm)
            del args, preq, y
        wd = wd_i8 = None


def _dist_experts(
    moe: m.MultiHeadMoE,
    x_heads: torch.Tensor,
    dist_ctx: DistContext,
    options: Swap,
    interrupt,
    *,
    staging: Optional[PinnedStaging] = None,
    prefetcher: Optional[LayerMoEPrefetcher] = None,
    gemm_backend: str = "triton_v2",
) -> torch.Tensor:
    """Execute THIS rank's local_heads = num_heads // W MoE heads over all S_total rows."""
    rows, local_h, d = x_heads.shape
    E = moe.num_experts
    head_start = dist_ctx.rank * local_h
    gate: ShardedMatrix = moe.source_W_gate_up
    down: ShardedMatrix = moe.source_W_down

    r_lo = head_start * E
    r_hi = (head_start + local_h) * E
    routing = moe.router.weight[r_lo:r_hi].view(local_h, E, d)
    bias = moe.router.expert_bias[r_lo:r_hi].view(local_h, E)

    out = torch.empty_like(x_heads)
    sort_dtype = torch.int16 if E <= 32767 else torch.int32

    tokens_by_head, weights_by_head, count_rows = [], [], []
    for h in range(local_h):
        interrupt()
        scores = torch.sigmoid(F.linear(x_heads[:, h].float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        w = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.to(sort_dtype).argsort(stable=True)
        count_rows.append(torch.bincount(flat, minlength=E))
        tokens_by_head.append((order // moe.top_k).to(torch.int32))
        weights_by_head.append(w.flatten()[order])
        del scores, flat, ids, order, w
    counts_all = torch.stack(count_rows).tolist()
    del count_rows

    use_int8_w8a8 = gemm_backend == "int8_w8a8"
    prequant_rotated_heads = (
        use_int8_w8a8
        and gate.rotated
        and x_heads.is_cuda
        and d % 256 == 0
        and (
            gate.fmt in ("swiglu_53_convrot", "asym_w4a8_int8")
            or (gate.fmt == "int8_tensorwise" and options.fast_grouped_mm)
        )
    )
    if gate.rotated and not prequant_rotated_heads:
        for chunk in x_heads.split(options.token_chunk):
            chunk.copy_(rotate(chunk))

    def _prepare_head(head: torch.Tensor) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not prequant_rotated_heads:
            return None, None
        head_in = head if head.stride(1) == 1 else head.contiguous()
        head_preq = rotate256_quant_int8(head_in)
        if head_preq is not None:
            return head_preq
        for chunk in head.split(options.token_chunk):
            chunk.copy_(rotate(chunk))
        return None, None

    triton_swiglu = can_use_triton_swiglu(x_heads.device, x_heads.dtype)
    limit = min(32768, max(4096, options.token_chunk * (32 if triton_swiglu else 8)))

    if prefetcher is not None and prefetcher.is_whole_ready:
        gpu_gate, gpu_down = prefetcher.wait_and_get()
        batch = min(64, max(options.experts_per_batch, 64))
        fast_limit = min(65536, max(limit, 65536)) if triton_swiglu else limit
        for h in range(local_h):
            interrupt()
            counts = counts_all[h]
            if not any(counts):
                out[:, h].zero_()
                continue
            head = x_heads[:, h]
            head_q, head_s = _prepare_head(head)
            tokens_h = tokens_by_head[h]
            weights_h = weights_by_head[h]
            acc = torch.zeros(rows, d, device=x_heads.device, dtype=torch.float32)
            begin = 0
            for i in range(0, E, batch):
                lengths_b = counts[i : i + batch]
                total = sum(lengths_b)
                if not total:
                    continue
                lo, hi = h * E + i, h * E + min(E, i + batch)
                gs = _slice_bank(gate.fmt, gpu_gate, lo, hi)
                ds = _slice_bank(down.fmt, gpu_down, lo, hi)
                _run_expert_batch_fast(
                    head, tokens_h, weights_h, begin, begin + total, lengths_b,
                    gs, ds, gate, down, options, fast_limit, acc, gemm_backend,
                    head_q=head_q, head_s=head_s,
                )
                begin += total
            out[:, h].copy_(acc)
            del acc, head_q, head_s
            tokens_by_head[h] = weights_by_head[h] = None
        prefetcher.release()
        return out

    batch = options.experts_per_batch
    schedule = []
    for h in range(local_h):
        counts = counts_all[h]
        begin = 0
        had_any = False
        for i in range(0, E, batch):
            lengths_b = counts[i : i + batch]
            total = sum(lengths_b)
            if total:
                schedule.append((h, h * E + i, h * E + min(E, i + batch), lengths_b, begin, begin + total))
                begin += total
                had_any = True
        if not had_any:
            out[:, h].zero_()

    raw_spans = [(lo, hi) for _, lo, hi, _, _, _ in schedule]
    prefetch = options.prefetch and x_heads.is_cuda
    with BankReader(gate, down, x_heads.device, prefetch, staging=staging) as reader:
        cur_h = -1
        acc = head = head_q = head_s = tokens_h = weights_h = None
        events = []
        for (h, lo, hi, lengths_b, begin, end), (gs, ds) in zip(schedule, reader.batches(raw_spans)):
            if h != cur_h:
                if cur_h >= 0:
                    out[:, cur_h].copy_(acc)
                    del acc, head_q, head_s
                    head_q = head_s = None
                    tokens_by_head[cur_h] = weights_by_head[cur_h] = None
                interrupt()
                cur_h = h
                head = x_heads[:, h]
                head_q, head_s = _prepare_head(head)
                tokens_h = tokens_by_head[h]
                weights_h = weights_by_head[h]
                acc = torch.zeros(rows, d, device=x_heads.device, dtype=torch.float32)
            if len(events) >= 2:
                events.pop(0).synchronize()
            _run_expert_batch_fast(
                head, tokens_h, weights_h, begin, end, lengths_b,
                gs, ds, gate, down, options, limit, acc, gemm_backend,
                head_q=head_q, head_s=head_s,
            )
            if reader.pool is not None:
                events.append(torch.cuda.current_stream(x_heads.device).record_event())
            del gs, ds
        if cur_h >= 0:
            out[:, cur_h].copy_(acc)
            del acc, head_q, head_s
    return out


def _dist_mlp(
    module: torch.nn.Module,
    x: torch.Tensor,
    ctx: m.ForwardContext,
    dist_ctx: DistContext,
    options: Swap,
    interrupt,
    *,
    staging: Optional[PinnedStaging] = None,
    prefetcher: Optional[LayerMoEPrefetcher] = None,
    gemm_backend: str = "triton_v2",
    overlap_comm: bool = False,
) -> torch.Tensor:
    fp16_fast = gemm_backend in ("fp16_fast", "triton_fp16")
    for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
        x[sl].copy_(module.pre_norm(x[sl], sizes))
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options, fp16_fast=fp16_fast)

    pre_rotated = all(
        p.matrix.rotated
        for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
    )
    if pre_rotated:
        for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
            x[sl].copy_(rotate(x[sl]))

    split_out = module.split_linear(x, options.token_chunk, rotated=pre_rotated, fp16_fast=fp16_fast)
    split_heads = split_out.view(len(x), module.moe_mlp.num_heads, module.moe_mlp.d_head)

    if dist_ctx.is_distributed and overlap_comm and dist_ctx.comm_stream is not None:
        routed_in, comm_ev = dist_ctx.seq_to_head_async(split_heads, buf_tag="moe_s2h")
        del split_out, split_heads
        shared = _ffn(
            x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
            rotated=pre_rotated, fp16_fast=fp16_fast,
        )
        _ffn(
            x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
            add_to=shared, rotated=pre_rotated, fp16_fast=fp16_fast,
        )
        if comm_ev is not None:
            torch.cuda.current_stream(x.device).wait_event(comm_ev)
    else:
        routed_in = dist_ctx.seq_to_head(split_heads, buf_tag="moe_s2h")
        del split_out, split_heads
        shared = None

    routed_heads = _dist_experts(
        module.moe_mlp,
        routed_in,
        dist_ctx,
        options,
        interrupt,
        staging=staging,
        prefetcher=prefetcher,
        gemm_backend=gemm_backend,
    )
    routed_seq = dist_ctx.head_to_seq(routed_heads, buf_tag="moe_h2s").reshape(len(x), -1)
    del routed_heads
    routed = module.merge_linear(routed_seq, options.token_chunk, fp16_fast=fp16_fast)
    del routed_seq

    if shared is None:
        shared = _ffn(
            x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
            rotated=pre_rotated, fp16_fast=fp16_fast,
        )
        _ffn(
            x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
            add_to=shared, rotated=pre_rotated, fp16_fast=fp16_fast,
        )
    return routed.add_(shared)


def _dist_attention(
    a: m.Attention,
    x: torch.Tensor,
    rope_local: torch.Tensor,
    ctx: m.ForwardContext,
    dist_ctx: DistContext,
    options: Swap,
    *,
    attn_backend: str = "fa2",
    fp16_fast: bool = False,
    prefetcher: Optional[LayerMoEPrefetcher] = None,
) -> torch.Tensor:
    """SP + Ulysses Attention with exact MAGI-2 learned softmax sinks."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    s_local = len(x)
    gates = x.new_empty((s_local, H), dtype=torch.float32)
    q = x.new_empty((s_local, H, D))
    k = x.new_empty((s_local, G, D))
    v = torch.empty_like(k)

    active = -1
    w = None
    for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = a.linear_qkv.weight_for(idx, x.device)
            active = idx
        rows = a.pre_norm(x[sl], sizes)
        gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        raw = fast_linear(rotate(rows) if a.linear_qkv.matrix.rotated else rows, w, fp16_fast=fp16_fast)
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = ctx.perm[sl]
        coord = rope_local[pos]
        q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord)
        k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
    del w

    q_full, k_full, v_full = dist_ctx.seq_to_head_qkv(q, k, v)
    if dist_ctx.is_distributed:
        del q, k, v
    sinks_local = a.sinks.chunk(dist_ctx.world_size, dim=-1)[dist_ctx.rank]

    # Start async MoE H2D prefetch ONLY during pure-compute attention (never overlapping NCCL PCIe!)
    if prefetcher is not None:
        if dist_ctx.is_distributed and dist_ctx.copy_stream is not None and x.is_cuda:
            dist_ctx.copy_stream.wait_stream(torch.cuda.current_stream(x.device))
        prefetcher.start()

    attended_full = fast_attention_with_sinks(
        q_full,
        k_full,
        v_full,
        sinks_local,
        ctx.valid,
        backend=attn_backend,
        reuse_query=True,
    )
    if not dist_ctx.is_distributed:
        del k_full, v_full

    if prefetcher is not None and prefetcher._ready_event is not None and x.is_cuda:
        torch.cuda.current_stream(x.device).wait_event(prefetcher._ready_event)

    attended_local = dist_ctx.head_to_seq(attended_full, buf_tag="attn_h2s")

    active = -1
    w = None
    for sl, kind, _ in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = a.linear_proj.weight_for(idx, x.device)
            active = idx
        part = attended_local[ctx.perm[sl]].float().mul_(gates[sl, :, None]).flatten(1).bfloat16()
        out_chunk = fast_linear(rotate(part) if a.linear_proj.matrix.rotated else part, w, fp16_fast=fp16_fast)
        x[sl].copy_(out_chunk)
    return x


@torch.inference_mode()
def run_dist_layer(
    path: Path,
    i: int,
    hidden_local: torch.Tensor,
    rope_local: torch.Tensor,
    ctx_local: m.ForwardContext,
    cfg: ModelConfig,
    dist_ctx: DistContext,
    options: Swap = Swap(),
    interrupt=lambda: None,
    cache: Optional[ShardedHostCache] = None,
    *,
    staging: Optional[PinnedStaging] = None,
    attn_backend: str = "fa2",
    gemm_backend: str = "triton_v2",
    use_fused_ops: bool = True,
    overlap_comm: bool = False,
    layer_timings: Optional[dict] = None,
    overlay: Optional[DenseOverlay] = None,
) -> torch.Tensor:
    """Execute one MAGI-2 transformer layer across world_size devices with SP + Ulysses + Head-EP."""
    t_start = time.perf_counter() if layer_timings is not None else 0.0
    fp16_fast = gemm_backend in ("fp16_fast", "triton_fp16")
    with safe_open(path, framework="pt", device="cpu") as raw_f:
        cm = overlay.wrap_layer(raw_f, i) if overlay is not None else nullcontext(raw_f)
        with cm as f:
            with torch.device("meta"):
                layer = m.TransformerLayer(cfg, i)
            _load_sharded(f, layer, f"block.layers.{i}.", hidden_local.device, dist_ctx, cache, source=path)

            prefetcher = None
            if isinstance(layer.mlp, m.MoELayer):
                prefetcher = LayerMoEPrefetcher(
                    layer.mlp.moe_mlp.source_W_gate_up,
                    layer.mlp.moe_mlp.source_W_down,
                    hidden_local.device,
                    dist_ctx.copy_stream,
                )

            s = hidden_local.view(len(hidden_local), layer.n, -1)

            interrupt()
            t_a0 = time.perf_counter() if layer_timings is not None else 0.0
            post, res, x = mhc_pre_fused(layer.mhc_attn, s, ctx_local.sizes, options.token_chunk, fast=use_fused_ops)
            out = _dist_attention(
                layer.attention, x, rope_local, ctx_local, dist_ctx, options,
                attn_backend=attn_backend, fp16_fast=fp16_fast, prefetcher=prefetcher,
            )
            del x
            mhc_post_inplace(s, out, post, res, fast=use_fused_ops)
            del out, res, post
            if layer_timings is not None:
                if hidden_local.is_cuda:
                    torch.cuda.synchronize(hidden_local.device)
                layer_timings["attn_s"] = layer_timings.get("attn_s", 0.0) + (time.perf_counter() - t_a0)

            interrupt()
            t_m0 = time.perf_counter() if layer_timings is not None else 0.0
            post, res, x = mhc_pre_fused(layer.mhc_mlp, s, ctx_local.sizes, options.token_chunk, fast=use_fused_ops)
            out = _dist_mlp(
                layer.mlp, x, ctx_local, dist_ctx, options, interrupt,
                staging=staging, prefetcher=prefetcher, gemm_backend=gemm_backend,
                overlap_comm=overlap_comm,
            )
            del x
            mhc_post_inplace(s, out, post, res, fast=use_fused_ops)
            del out, res, post
            if prefetcher is not None:
                prefetcher.release()
            if layer_timings is not None:
                if hidden_local.is_cuda:
                    torch.cuda.synchronize(hidden_local.device)
                layer_timings["mlp_s"] = layer_timings.get("mlp_s", 0.0) + (time.perf_counter() - t_m0)
                layer_timings["total_s"] = layer_timings.get("total_s", 0.0) + (time.perf_counter() - t_start)

    return hidden_local


class DistStreamingTransformer:
    """Multi-GPU StreamingTransformer with sharded VRAM + Pinned RAM + RAM caches."""

    def __init__(
        self,
        root: Path,
        options: Swap,
        dist_ctx: DistContext,
        on_layer=lambda: None,
        interrupt=lambda: None,
        cfg: Optional[ModelConfig] = None,
        *,
        files: Optional[list[Path]] = None,
        vram_budget_gb: Optional[float] = None,
        pinned_ram_gb: Optional[float] = None,
        ram_budget_gb: Optional[float] = None,
        vram_reserve_gb: float = 4.5,
        moe_only_host: Optional[bool] = None,
        attn_backend: str = "fa2",
        gemm_backend: str = "triton_v2",
        use_fused_ops: bool = True,
        overlap_comm: bool = False,
        dense_overlay: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg or load_magi2_config().arch_config
        self.dist_ctx = dist_ctx
        self.options = options
        self.on_layer = on_layer
        self.interrupt = interrupt
        self.attn_backend = attn_backend
        self.gemm_backend = gemm_backend
        self.use_fused_ops = use_fused_ops
        self.overlap_comm = overlap_comm
        self._device = dist_ctx.device

        self.files = inspect_checkpoint(root, self.cfg.num_layers) if files is None else list(files)
        if len(self.files) != self.cfg.num_layers + 1:
            raise ValueError(f"Expected MAGI-2 adapters and {self.cfg.num_layers} layer shards")

        if moe_only_host is None:
            ckpt_bytes = sum(f.stat().st_size for f in self.files)
            moe_only_host = bool(dist_ctx.world_size >= 2 and ckpt_bytes > 80 * _GIB)

        v_gb = options.vram_cache_gb if vram_budget_gb is None else vram_budget_gb
        r_gb = options.ram_cache_gb if ram_budget_gb is None else ram_budget_gb
        p_gb = 0.0 if pinned_ram_gb is None else pinned_ram_gb
        self.cache = (
            ShardedHostCache(
                self._device,
                vram_gb=v_gb,
                pinned_ram_gb=p_gb,
                ram_gb=r_gb,
                moe_only_host=moe_only_host,
                vram_reserve_gb=vram_reserve_gb,
            )
            if (v_gb > 0 or p_gb > 0 or r_gb > 0)
            else None
        )

        self._staging = PinnedStaging() if (options.prefetch and self._device.type == "cuda") else None
        self._overlay = DenseOverlay(dense_overlay, self.cfg.num_layers) if dense_overlay is not None else None
        self._disk_plan = None
        self.last_timings: dict = {}

        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load_sharded(f, pre, "pre_adapter.", self._device, dist_ctx)
            self.post = _load_sharded(f, post, "post_adapter.", self._device, dist_ctx)

    def close(self) -> None:
        if self._staging is not None:
            self._staging.clear()
            self._staging = None
        if self._overlay is not None:
            self._overlay.close()
            self._overlay = None
        if self.cache is not None:
            self.cache.close()
        self.dist_ctx.clear_buffers()

    def release_cache(self) -> None:
        if self.cache is not None:
            self.cache.clear()

    def _run_layers(self, hidden_local: torch.Tensor, rope_local: torch.Tensor, ctx_local: m.ForwardContext):
        layer_files = self.files[1:]
        ws, rank = self.dist_ctx.world_size, self.dist_ctx.rank
        warm_enabled = self.options.prefetch and hidden_local.is_cuda and supports_readahead()
        workers = max(1, readahead_workers(hidden_local.device, None) // max(1, min(ws, 4))) if warm_enabled else 1

        if self._disk_plan is None:
            step_ranges = (
                [rank_uncached_file_ranges(f, rank, ws) for f in layer_files]
                if warm_enabled
                else [[] for _ in layer_files]
            )
            step_bytes = [sum(b - a for a, b in r) for r in step_ranges]
            total_bytes = sum(step_bytes) * ws
            evict_uncached = bool(
                ws == 1
                and warm_enabled
                and total_bytes
                and total_bytes > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES)
            )
            with ShardWarmer(warm_enabled and bool(sum(step_bytes)), workers=workers) as warmer:
                if step_ranges and step_ranges[0]:
                    warmer.schedule(layer_files[0], step_ranges[0], current_bytes=0)
                for i, file in enumerate(layer_files):
                    if i + 1 < len(layer_files) and step_ranges[i + 1]:
                        warmer.schedule(layer_files[i + 1], step_ranges[i + 1], current_bytes=step_bytes[i])
                    run_dist_layer(
                        file, i, hidden_local, rope_local, ctx_local, self.cfg, self.dist_ctx,
                        self.options, self.interrupt, self.cache,
                        staging=self._staging,
                        attn_backend=self.attn_backend,
                        gemm_backend=self.gemm_backend,
                        use_fused_ops=self.use_fused_ops,
                        overlap_comm=self.overlap_comm,
                        layer_timings=self.last_timings,
                        overlay=self._overlay,
                    )
                    warmer.finish_layer(file, evict=evict_uncached)
                    self.on_layer()
            if self.cache:
                self.cache.frozen = True
            cached_keys = set(self.cache.tensors.keys()) if self.cache else None
            self._disk_plan = [
                (r, sum(b - a for a, b in r))
                for r in (rank_uncached_file_ranges(f, rank, ws, cached_keys) for f in layer_files)
            ]
            return

        disk_indices = [i for i, (r, _) in enumerate(self._disk_plan) if r]
        total_disk = sum(b for _, b in self._disk_plan) * ws
        evict_uncached = bool(
            ws == 1
            and warm_enabled
            and total_disk
            and total_disk > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES)
        )
        with ShardWarmer(warm_enabled and bool(disk_indices), workers=workers) as warmer:
            if disk_indices:
                u0 = disk_indices[0]
                warmer.schedule(layer_files[u0], self._disk_plan[u0][0], current_bytes=0)
            pos = 0
            for i, file in enumerate(layer_files):
                is_disk = pos < len(disk_indices) and disk_indices[pos] == i
                if is_disk and pos + 1 < len(disk_indices):
                    u_next = disk_indices[pos + 1]
                    warmer.schedule(layer_files[u_next], self._disk_plan[u_next][0],
                                    current_bytes=self._disk_plan[i][1])
                run_dist_layer(
                    file, i, hidden_local, rope_local, ctx_local, self.cfg, self.dist_ctx,
                    self.options, self.interrupt, self.cache,
                    staging=self._staging,
                    attn_backend=self.attn_backend,
                    gemm_backend=self.gemm_backend,
                    use_fused_ops=self.use_fused_ops,
                    overlap_comm=self.overlap_comm,
                    layer_timings=self.last_timings,
                    overlay=self._overlay,
                )
                if is_disk:
                    warmer.finish_layer(file, evict=evict_uncached)
                    pos += 1
                self.on_layer()

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        self.last_timings = {}
        start, end = self.dist_ctx.row_range(x.shape[0])
        is_text = modality == m.TEXT
        t_start = int(is_text[:start].sum().item())
        t_end = int(is_text[:end].sum().item())
        text_local = text[t_start:t_end]
        x_local = x[start:end]
        coords_local = coords[start:end]
        modality_local = modality[start:end]
        tf_local = time_features[start:end]

        ctx_local = m.ForwardContext(modality_local, valid)
        rope_local = self.pre.rope(coords_local)
        size = self.options.token_chunk
        hidden_local = x_local.new_empty(len(x_local), self.pre.width, dtype=torch.bfloat16)

        text_projection = None
        p = 0
        for sl, kind, sizes in chunks(ctx_local.sizes, size):
            idx = ctx_local.perm[sl]
            n = sizes[m.TEXT]
            if kind == m.TEXT:
                if text_projection is None:
                    emb = self.pre.text_embedder
                    text_projection = emb.weight.to(x_local.device), emb.bias.to(x_local.device)
                hidden_local[sl] = F.linear(text_local[p : p + n].float(), *text_projection)
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                hidden_local[sl] = emb(x_local[idx, : emb.in_features].float())
            hidden_local[sl, : tf_local.shape[1]] = tf_local[idx]
            p += n
        del text_projection

        self._run_layers(hidden_local, rope_local, ctx_local)

        out_local = x_local.new_zeros(len(x_local), self.post.out_dim)
        for sl, kind, _ in chunks(ctx_local.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden_local[sl], None, [], 1e-6, torch.float32)
            out_local[ctx_local.perm[sl], : linear.out_features] = linear(normed).to(out_local.dtype)

        return self.dist_ctx.gather_rows(out_local)


class DistSequence:
    """Identical to upstream Sequence, padded to a multiple of dist_ctx.world_size."""

    def __init__(
        self,
        cfg,
        *,
        grid: tuple[int, int, int],
        fps: float,
        stride: int,
        audio_len: int,
        text: torch.Tensor,
        refs: References,
        dist_ctx: DistContext,
    ) -> None:
        device = dist_ctx.device
        ws = dist_ctx.world_size
        self.cfg, self.grid, self.device = cfg, grid, device
        self.V, self.A, L = math.prod(grid), audio_len, text.shape[0]
        chunks_ref = [(m.AUDIO, a) for a in refs.audios]
        chunks_ref += [(m.VIDEO, tokens(i)) for i in refs.images] + [(m.VIDEO, tokens(v)) for v in refs.videos]
        sizes = [self.V, self.A, L] + [rows.shape[0] for _, rows in chunks_ref]
        self.valid = sum(sizes)
        self.total = math.ceil(self.valid / ws) * ws
        pad = self.total - self.valid

        modality = [m.VIDEO, m.AUDIO, m.TEXT] + [mod for mod, _ in chunks_ref] + [m.TEXT]
        self.modality = torch.repeat_interleave(
            torch.tensor(modality, device=device), torch.tensor(sizes + [pad], device=device)
        )
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=device)
        pad_coords = to_4axis(pad_coords, torch.zeros(pad, device=device), zero_thw=True)
        self.coords = torch.cat(_coords(cfg, grid, fps, stride, audio_len, L, refs, device) + [pad_coords])

        self.static_x = torch.zeros(self.total, 64, device=device)
        start = self.V + self.A + L
        for _, rows in chunks_ref:
            self.static_x[start : start + rows.shape[0], : rows.shape[1]] = rows.float()
            start += rows.shape[0]
        self.text = torch.cat([text, text.new_zeros(pad, text.shape[1])])

    def forward(
        self,
        model: DistStreamingTransformer,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float,
    ):
        x = self.static_x.clone()
        x[: self.V, : video.shape[0]] = tokens(video).float()
        raw_t = torch.zeros(self.total, device=self.device)
        raw_t[: self.V] = video_t.float().to(self.device).repeat_interleave(self.V // video_t.numel())
        if self.A:
            x[self.V : self.V + self.A, : audio.shape[1]] = audio.float()
            raw_t[self.V : self.V + self.A] = audio_t
        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, raw_t)
        time_features[self.valid :] = 0

        out = model(x, self.text, self.coords, self.modality, time_features, self.valid)
        T, H, W = self.grid
        video_v = out[: self.V, : video.shape[0]].reshape(T, H, W, -1).permute(3, 0, 1, 2)
        audio_v = out[self.V : self.V + self.A]
        return video_v, audio_v


@torch.inference_mode()
def dist_sample_rank(
    root: Path,
    swap: Swap,
    text: torch.Tensor,
    width: int,
    height: int,
    seconds: float,
    fps: float,
    steps: int,
    seed: int,
    dist_ctx: DistContext,
    *,
    first_frame: Optional[torch.Tensor] = None,
    files: Optional[list[Path]] = None,
    dense_overlay: Optional[Path] = None,
    cfg=None,
    attn_backend: str = "fa2",
    gemm_backend: str = "triton_v2",
    quant_comm: Optional[str] = None,
    vram_budget_gb: Optional[float] = None,
    ram_budget_gb: Optional[float] = None,
    pinned_ram_gb: Optional[float] = None,
    vram_reserve_gb: float = 4.5,
    moe_only_host: Optional[bool] = None,
    use_fused_ops: bool = True,
    overlap_comm: bool = False,
    progress: Callable[[int, int], None] = lambda done, total: None,
    interrupt: Callable[[], None] = lambda: None,
    existing_model: Optional[DistStreamingTransformer] = None,
    keep_model: bool = False,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], dict, Optional[DistStreamingTransformer]]:
    """Run one rank's slice of multi-GPU MAGI-2 Euler denoising.

    Returns (video_cpu, audio_cpu, stats, retained_model_or_None).
    """
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    if quant_comm is not None:
        dist_ctx.quant_comm = quant_comm
    device = dist_ctx.device
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)

    full_cfg = cfg or load_magi2_config()
    arch_cfg = full_cfg.arch_config if hasattr(full_cfg, "arch_config") else full_cfg
    ec = full_cfg.evaluation_config if hasattr(full_cfg, "evaluation_config") else load_magi2_config().evaluation_config

    interrupt()
    video = _noise((48, *grid), seed, "base_video", device)
    audio = _noise((a, 64), seed, "base_audio", device)
    seq = DistSequence(
        ec.data_proxy_config,
        grid=grid,
        fps=fps,
        stride=4,
        audio_len=a,
        text=text.to(device),
        refs=References(),
        dist_ctx=dist_ctx,
    )
    schedule = torch.linspace(1.0, 0.0, steps + 1, device="cpu")
    vt = ec.shift * schedule / (1 + (ec.shift - 1) * schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1) * schedule)

    layers = arch_cfg.num_layers
    done = 0

    def advance():
        nonlocal done
        done += 1
        if dist_ctx.rank == 0:
            progress(done, steps * layers)

    if existing_model is not None:
        model = existing_model
        model.options = swap
        model.on_layer = advance
        model.interrupt = interrupt
        model.attn_backend = attn_backend
        model.gemm_backend = gemm_backend
        model.use_fused_ops = use_fused_ops
        model.overlap_comm = overlap_comm
    else:
        model = DistStreamingTransformer(
            root=root,
            options=swap,
            dist_ctx=dist_ctx,
            on_layer=advance,
            interrupt=interrupt,
            cfg=arch_cfg,
            files=files,
            vram_budget_gb=vram_budget_gb,
            pinned_ram_gb=pinned_ram_gb,
            ram_budget_gb=ram_budget_gb,
            vram_reserve_gb=vram_reserve_gb,
            moe_only_host=moe_only_host,
            attn_backend=attn_backend,
            gemm_backend=gemm_backend,
            use_fused_ops=use_fused_ops,
            overlap_comm=overlap_comm,
            dense_overlay=dense_overlay,
        )

    step_stats = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    completed = False
    try:
        for i in range(steps):
            interrupt()
            dist_ctx.barrier()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            io0 = _storage_bytes()
            t0 = time.perf_counter()

            times = vt[i].repeat(t)
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
                times[0] = 0
            v, u = seq.forward(model, video, times, audio, float(at[i]))
            video.sub_(v * (vt[i] - vt[i + 1]).to(device))
            audio.sub_(u * (at[i] - at[i + 1]).to(device))
            if first_frame is not None:
                video[:, :1].copy_(first_frame)
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i + 1}")

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dist_ctx.barrier()
            elapsed = time.perf_counter() - t0
            io1 = _storage_bytes()
            read_gb = round((io1 - io0) / 1e9, 3) if (io0 is not None and io1 is not None and io1 >= io0) else None
            cache_gib = model.cache.used_gib() if model.cache else (0.0, 0.0, 0.0)
            peak_alloc = round(torch.cuda.max_memory_allocated(device) / _GIB, 2) if device.type == "cuda" else 0.0
            peak_res = round(torch.cuda.max_memory_reserved(device) / _GIB, 2) if device.type == "cuda" else 0.0
            rec = {
                "step": i + 1,
                "elapsed_s": round(elapsed, 3),
                "attn_s": round(model.last_timings.get("attn_s", 0.0), 3),
                "mlp_s": round(model.last_timings.get("mlp_s", 0.0), 3),
                "rank_read_gb": read_gb,
                "cache_vram_gib": round(cache_gib[0], 2),
                "cache_pinned_gib": round(cache_gib[1], 2),
                "cache_ram_gib": round(cache_gib[2], 2),
                "peak_alloc_gib": peak_alloc,
                "peak_reserved_gib": peak_res,
            }
            step_stats.append(rec)
            if dist_ctx.rank == 0:
                log.info(
                    "MAGI-2 step %d/%d (W=%d): %.2fs (attn=%.2fs, mlp=%.2fs) | cache/rank=(%.1fG VRAM, %.1fG pin, %.1fG RAM) | peak=%.1fG",
                    i + 1, steps, dist_ctx.world_size, elapsed, rec["attn_s"], rec["mlp_s"],
                    cache_gib[0], cache_gib[1], cache_gib[2], peak_res,
                )

        stats = {
            "world_size": dist_ctx.world_size,
            "tokens_valid": int(seq.valid),
            "tokens_total": int(seq.total),
            "grid": list(grid),
            "audio_len": int(a),
            "attn_backend": attn_backend,
            "gemm_backend": gemm_backend,
            "quant_comm": dist_ctx.quant_comm,
            "steps": step_stats,
            "total_denoise_s": round(sum(r["elapsed_s"] for r in step_stats), 3),
        }
        completed = True
        retained = model if (keep_model and model.cache is not None and model.cache.frozen) else None
        if dist_ctx.rank == 0:
            return video.cpu(), audio.cpu(), stats, retained
        return None, None, stats, retained
    finally:
        if not completed or not keep_model or model.cache is None or not model.cache.frozen:
            model.close()
            if not completed:
                model.release_cache()
            del model
