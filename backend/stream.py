"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import magi2 as m
from .grouped import (
    can_use_int8_grouped_mm,
    can_use_triton_swiglu,
    fast_attn_gate_mul_inplace,
    fast_mhc_mix,
    fast_mhc_post,
    fast_rms_norm,
    grouped_mm,
    grouped_mm_int8,
    prepare_groups,
    swiglu7,
    swiglu7_rotate,
)
from .magi2_config import load_config
from .sn_qtip import (
    dequant_sn_qtip_down_bf16,
    dequant_sn_qtip_gate_up_bf16,
    fused_sn_qtip_gate_up_swiglu,
    fused_sn_qtip_gate_up_swiglu_prequant,
    rotate256_quant_int8_tiers,
    should_use_fused_sn_qtip_gate_up,
    sn_qtip_down_mm,
    swiglu7_rot256_quant_int8_tiers,
    unpack_sn_qtip_down_to_int8,
    unpack_sn_qtip_gate_up_to_int8,
)
from .swiglu535 import (
    can_use_int8_tensor_cores,
    fused_swiglu53_gate_up_swiglu,
    fused_swiglu53_gate_up_swiglu_prequant,
    grouped_mm_int8_w8a8,
    grouped_mm_int8_w8a8_prequant,
    rotate256_quant_int8,
    should_use_fused_gate_up,
    swiglu7_rot256_quant_int8,
    unpack_asym_w4a8_to_int8,
    unpack_lm5_bp_to_int8,
    unpack_swiglu53_to_int8,
)
from .weights import (
    BankReader,
    HostCache,
    Matrix,
    PinnedStaging,
    ShardWarmer,
    StreamingStats,
    Swap,
    _EVICT_RESERVE_BYTES,
    _GIB,
    _checkpoint_tier_bytes,
    _probe_o_direct_file,
    _readahead_capacity,
    _stripe_cache_enabled,
    supports_readahead,
    _unified_memory,
    readahead_workers,
    _cuda_headroom,
    to_device,
    inspect_checkpoint,
    is_shared_part,
    plan_striped_cache,
    rotate,
    uncached_file_ranges,
    uncached_file_ranges_for_layer,
    unpack,
)

_HIGH_VRAM_INT8_HEADROOM = 10 * _GIB


def config():
    return load_config(str(Path(__file__).with_name("magi2.json")))


def chunks(sizes, step):
    """Contiguous token intervals with their modality and corresponding RMSNorm sizes."""
    start = 0
    for i, size in enumerate(sizes):
        for offset in range(0, size, step):
            n = min(size - offset, step)
            yield slice(start + offset, start + offset + n), i, [n if j == i else 0 for j in range(len(sizes))]
        start += size


class Projector(torch.nn.Module):
    def __init__(self, source, matrix):
        super().__init__()
        self.matrix = matrix
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def weight_for(self, kind, device):
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        return self.matrix.materialize(i*d, (i+1)*d, device)

    def forward(self, x, step, *, rotated=False):
        # Split/merge projections have one weight across all modalities.
        weight = self.weight_for(0, x.device)
        out = x.new_empty(len(x), self.out_features)
        need_rotate = self.matrix.rotated and not rotated
        if not need_rotate:
            torch.mm(x, weight.T, out=out)
            return out
        for src, dst in zip(x.split(step), out.split(step)):
            torch.mm(rotate(src), weight.T, out=dst)
        return out


def _load(handle, module, prefix, device, cache=None, *, source=None, layer_idx=None):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = Matrix(handle, prefix + name + ".weight", old.weight.shape, cache)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            num_heads = getattr(obj, "num_heads", 1)
            setattr(
                obj,
                "source_" + attr,
                Matrix(
                    handle, prefix + name, param.shape, cache,
                    source=source, num_heads=num_heads, layer_idx=layer_idx,
                ),
            )
            delattr(obj, attr)
            continue
        v = handle.get_tensor(prefix + name)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        # Only used while preparing a step. Keep the 480 MiB text projection
        # on its CPU mapping across the 40 transformer layers.
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = to_device(v, device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options, add_to=None, *, rotated=False):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    need_rotate = g.rotated and not rotated
    fuse_int8_rot = p.fmt == "int8_tensorwise" and p.rotated and options.fast_grouped_mm
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        n, d = gate_up.out_features, down.out_features
        left = g.materialize(i*n, (i+1)*n, x.device)
        right = p.materialize(i*d, (i+1)*d, x.device)
        for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
            pair = F.linear(rotate(a) if need_rotate else a, left)
            if fuse_int8_rot:
                projected = swiglu7_rotate(pair, fast=True)
                del pair
            else:
                h = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                projected = rotate(h) if p.rotated else h
                del h
            if add_to is None:
                torch.mm(projected, right.T, out=b)
            else:
                b.add_(torch.mm(projected, right.T))
            del projected
        del left, right
    return result


def _experts(moe, x, options, interrupt, staging=None, *, on_consumed=None, reader=None, stats=None,
             reuse_input=False):
    """Route experts and stream paired gate/up and down tiles.

    Preserves the bounded one-head-at-a-time path for non-INT8 formats and
    low-VRAM devices. Uses continuous cross-head pipelining for INT8 only when
    ample VRAM headroom is available. Accepts an optional pre-opened ``reader``
    so Head 0 disk prefetch can start before Attention executes. When
    ``reuse_input=True`` and ``x`` is privately owned, writes each finished head
    back into ``x`` in place (saving 5.5 GiB peak VRAM at 720p 15s).
    """
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    out = src if (reuse_input and src.is_contiguous()) else torch.empty_like(src)
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    high_vram_int8 = (
        gate.fmt == "int8_tensorwise" and down.fmt == "int8_tensorwise"
        and options.fast_grouped_mm and x.is_cuda
        and _cuda_headroom(x.device) >= max(_HIGH_VRAM_INT8_HEADROOM, rows * 96 * 1024 + 2 * _GIB)
    )
    if reader is not None:
        if high_vram_int8:
            return _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias, stats=stats)
        return _heads(moe, options, interrupt, reader, src, out, routing, bias, stats=stats)
    with BankReader(gate, down, x.device, prefetch, staging=staging, on_consumed=on_consumed, stats=stats) as own_reader:
        if high_vram_int8:
            return _heads_int8_high_vram(moe, options, interrupt, own_reader, src, out, routing, bias, stats=stats)
        return _heads(moe, options, interrupt, own_reader, src, out, routing, bias, stats=stats)


def _slice_bank(fmt, parts, lo, hi):
    if lo == 0 and hi == parts[0].shape[0]:
        return parts
    return [t if is_shared_part(fmt, i, True) else t[lo:hi] for i, t in enumerate(parts)]


def _expert_chunks(lengths, limit):
    """Yield (e_lo, e_hi, offset, count, sub_lengths) groups bounded by limit rows.

    Keeps whole experts intact whenever an expert fits within limit, avoiding
    partial-tile weight re-reads and letting non-INT8 batches unpack only the
    active expert slice without holding gate and down weights together.
    """
    n_experts = len(lengths)
    i = 0
    offset = 0
    while i < n_experts:
        if lengths[i] == 0:
            i += 1
            continue
        if lengths[i] > limit:
            yield i, i + 1, offset, lengths[i], None
            offset += lengths[i]
            i += 1
            continue
        e_lo = i
        e_hi = i + 1
        chunk_rows = 0
        while i < n_experts and chunk_rows + lengths[i] <= limit:
            if lengths[i]:
                chunk_rows += lengths[i]
                e_hi = i + 1
            i += 1
        yield e_lo, e_hi, offset, chunk_rows, lengths[e_lo:e_hi]
        offset += chunk_rows


def _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                      options, limit, acc, *, head_q=None, head_s=None, stats=None):
    idx = tokens[begin:end]
    use_int8_tc = options.fast_grouped_mm and head.is_cuda and can_use_int8_tensor_cores(head.device)
    use_sn_qtip = (
        gate.fmt == "sn_qtip_l12"
        and down.fmt == "sn_qtip_l12"
    )
    use_swiglu535_tc = (
        use_int8_tc
        and gate.fmt == "swiglu_53_convrot"
        and down.fmt == "lm5_bp_convrot"
    )
    use_w4a8_tc = (
        use_int8_tc
        and gate.fmt == "asym_w4a8_int8"
        and down.fmt == "asym_w4a8_int8"
    )
    fuse_gate = (gate.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, gs))
    fuse_down = (down.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, ds))
    fuse_rot = down.fmt in ("int8_tensorwise", "asym_w4a8_int8") and down.rotated and options.fast_grouped_mm
    for lo, hi, offset, count, sizes in _expert_chunks(lengths, limit):
        gs_sub = _slice_bank(gate.fmt, gs, lo, hi)
        ds_sub = _slice_bank(down.fmt, ds, lo, hi)

        # Dedicated Super-Neuron QTIP-L12 path (INT8 TC with zero-spill multi-tier down + exact BF16 fallback).
        if use_sn_qtip:
            gu_spec, dn_spec = gate.spec, down.spec
            if use_int8_tc:
                # Hoist unpacked wg_i8 / wd_i8 outside the sub-chunk loop so oversized experts
                # (e.g. at 720p 15s) NEVER unpack twice, releasing wg_i8 on the final sub-chunk.
                wg_i8 = None
                wd_i8 = None
                for sub in range(0, count, limit):
                    start = offset + sub
                    stop = min(start + limit, offset + count)
                    take = idx[start:stop]
                    groups = prepare_groups(sizes if sizes is not None else (stop - start,))

                    if head_q is not None:
                        xq = head_q.index_select(0, take)
                        xs = head_s.index_select(0, take)
                        inp = None
                    else:
                        xq = xs = None
                        inp = head.index_select(0, take)

                    preq = None
                    args_fb = None
                    if wg_i8 is None and count <= limit and should_use_fused_sn_qtip_gate_up(groups):
                        hidden = (
                            fused_sn_qtip_gate_up_swiglu_prequant(xq, xs, gs_sub, gu_spec, groups)
                            if xq is not None
                            else fused_sn_qtip_gate_up_swiglu(inp, gs_sub, gu_spec, groups)
                        )
                        if hidden is not None:
                            if stats is not None and not stats.moe_kernel:
                                stats.moe_kernel = "SN-QTIP-L12 INT8 TC"
                            xq = xs = inp = None
                            preq = rotate256_quant_int8_tiers(hidden, dn_spec["tier_widths"])
                            if preq is None:
                                args_fb = rotate(hidden) if down.rotated else hidden
                            del hidden

                    if preq is None and args_fb is None:
                        if wg_i8 is None:
                            wg_i8 = unpack_sn_qtip_gate_up_to_int8(gs_sub, gu_spec)
                        pair = None
                        if wg_i8 is not None:
                            pair = (
                                grouped_mm_int8_w8a8_prequant(xq, xs, wg_i8[0], wg_i8[1], groups)
                                if xq is not None
                                else grouped_mm_int8_w8a8(inp, wg_i8[0], wg_i8[1], groups)
                            )
                            if pair is not None and stats is not None and not stats.moe_kernel:
                                stats.moe_kernel = "SN-QTIP-L12 INT8 TC"
                        if pair is None:
                            if inp is None:
                                inp = rotate(head.index_select(0, take)) if gate.rotated else head.index_select(0, take)
                            wg_bf = dequant_sn_qtip_gate_up_bf16(gs_sub, gu_spec)
                            pair = grouped_mm(inp, wg_bf, groups, fast=options.fast_grouped_mm)
                            del wg_bf
                            if stats is not None and not stats.moe_kernel:
                                stats.moe_kernel = "SN-QTIP-L12 BF16 fallback"
                        xq = xs = inp = None
                        if stop == offset + count:
                            wg_i8 = None
                        preq = swiglu7_rot256_quant_int8_tiers(pair, dn_spec["tier_widths"])
                        if preq is None:
                            h_tmp = swiglu7(pair, fast=options.fast_grouped_mm)
                            args_fb = rotate(h_tmp) if down.rotated else h_tmp
                            del h_tmp
                        del pair

                    if wd_i8 is None:
                        wd_i8 = unpack_sn_qtip_down_to_int8(ds_sub, dn_spec)
                    if preq is not None:
                        y = sn_qtip_down_mm(
                            preq[0], ds_sub, dn_spec, groups,
                            xs=preq[1], apply_convrot=False, wd_i8_cached=wd_i8,
                        )
                    else:
                        y = sn_qtip_down_mm(
                            args_fb, ds_sub, dn_spec, groups,
                            apply_convrot=False, wd_i8_cached=wd_i8,
                        )
                    scale = weights[begin + start:begin + stop]
                    acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                    del preq, args_fb, y
                wg_i8 = wd_i8 = None
                continue

            # Exact BF16 fallback (CPU, sm_103 B300, MAGI2_INT8_TC=0, or fast_grouped_mm=False).
            wg = dequant_sn_qtip_gate_up_bf16(gs_sub, gu_spec)
            wd = None
            for sub in range(0, count, limit):
                start = offset + sub
                stop = min(start + limit, offset + count)
                take = idx[start:stop]
                groups = prepare_groups(sizes if sizes is not None else (stop - start,))
                inp = head.index_select(0, take)
                pair = grouped_mm(inp, wg, groups, fast=options.fast_grouped_mm)
                if stats is not None and not stats.moe_kernel:
                    stats.moe_kernel = "SN-QTIP-L12 BF16 fallback"
                del inp
                if stop == offset + count:
                    wg = None
                hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                args = rotate(hidden) if down.rotated else hidden
                del hidden
                if wd is None:
                    wd = dequant_sn_qtip_down_bf16(ds_sub, dn_spec)
                y = grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
                scale = weights[begin + start:begin + stop]
                acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                del args, y
            wd = None
            continue

        # Zero-scratch fused INT8 Tensor Core path for SwiGLU-535 (excluded automatically on sm_103 B300).
        if use_swiglu535_tc:
            wg_i8 = None
            wd_i8 = None
            for sub in range(0, count, limit):
                start = offset + sub
                stop = min(start + limit, offset + count)
                take = idx[start:stop]
                groups = prepare_groups(sizes if sizes is not None else (stop - start,))

                if head_q is not None:
                    xq = head_q.index_select(0, take)
                    xs = head_s.index_select(0, take)
                    inp = None
                else:
                    xq = xs = None
                    inp = head.index_select(0, take)

                preq = None
                args_fb = None
                if should_use_fused_gate_up(groups):
                    hidden = (
                        fused_swiglu53_gate_up_swiglu_prequant(xq, xs, gs_sub, groups)
                        if xq is not None
                        else fused_swiglu53_gate_up_swiglu(inp, gs_sub, groups)
                    )
                    if hidden is not None:
                        if stats is not None and not stats.moe_kernel:
                            stats.moe_kernel = "SwiGLU-535 fused INT8 TC"
                        xq = xs = inp = None
                        preq = rotate256_quant_int8(hidden)
                        if preq is None:
                            args_fb = rotate(hidden) if down.rotated else hidden
                        del hidden

                if preq is None and args_fb is None:
                    if wg_i8 is None:
                        wg_i8 = unpack_swiglu53_to_int8(gs_sub)
                    pair = None
                    if wg_i8 is not None:
                        pair = (
                            grouped_mm_int8_w8a8_prequant(xq, xs, wg_i8[0], wg_i8[1], groups)
                            if xq is not None
                            else grouped_mm_int8_w8a8(inp, wg_i8[0], wg_i8[1], groups)
                        )
                        if pair is not None and stats is not None and not stats.moe_kernel:
                            stats.moe_kernel = "SwiGLU-535 2step INT8 TC"
                    if pair is None:
                        if inp is None:
                            inp = rotate(head.index_select(0, take)) if gate.rotated else head.index_select(0, take)
                        wg_bf = unpack(gate.fmt, gs_sub)
                        pair = grouped_mm(inp, wg_bf, groups, fast=options.fast_grouped_mm)
                        del wg_bf
                        if stats is not None and not stats.moe_kernel:
                            stats.moe_kernel = "SwiGLU-535 BF16 fallback"
                    xq = xs = inp = None
                    if stop == offset + count:
                        wg_i8 = None
                    preq = swiglu7_rot256_quant_int8(pair)
                    if preq is None:
                        args_fb = rotate(swiglu7(pair, fast=options.fast_grouped_mm)) if down.rotated else swiglu7(pair, fast=options.fast_grouped_mm)
                    del pair

                if wd_i8 is None:
                    wd_i8 = unpack_lm5_bp_to_int8(ds_sub)
                y = None
                if wd_i8 is not None:
                    if preq is not None:
                        y = grouped_mm_int8_w8a8_prequant(preq[0], preq[1], wd_i8[0], wd_i8[1], groups)
                    else:
                        y = grouped_mm_int8_w8a8(args_fb, wd_i8[0], wd_i8[1], groups)
                if y is None:
                    if args_fb is None:
                        args_fb = preq[0].float().mul_(preq[1][:, None]).to(torch.bfloat16)
                    wd_bf = unpack(down.fmt, ds_sub)
                    y = grouped_mm(args_fb, wd_bf, groups, fast=options.fast_grouped_mm)
                    del wd_bf

                scale = weights[begin + start:begin + stop]
                acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                del preq, args_fb, y
            wg_i8 = wd_i8 = None
            continue

        # Bit-exact W4A8 -> INT8 direct unpack + W8A8 INT8 Tensor Core path.
        if use_w4a8_tc:
            wg_i8 = unpack_asym_w4a8_to_int8(gs_sub)
            if wg_i8 is not None:
                wd_i8 = None
                for sub in range(0, count, limit):
                    start = offset + sub
                    stop = min(start + limit, offset + count)
                    take = idx[start:stop]
                    groups = prepare_groups(sizes if sizes is not None else (stop - start,))
                    inp = head.index_select(0, take)
                    pair = grouped_mm_int8_w8a8(inp, wg_i8[0], wg_i8[1], groups)
                    if pair is None:
                        wg_bf = unpack(gate.fmt, gs_sub)
                        pair = grouped_mm(inp, wg_bf, groups, fast=options.fast_grouped_mm)
                        del wg_bf
                    elif stats is not None and not stats.moe_kernel:
                        stats.moe_kernel = "W4A8 INT8 TC"
                    del inp
                    if stop == offset + count:
                        wg_i8 = None
                    preq = swiglu7_rot256_quant_int8(pair)
                    args_fb = None
                    if preq is None:
                        args_fb = swiglu7_rotate(pair, fast=True) if fuse_rot else rotate(swiglu7(pair, fast=options.fast_grouped_mm))
                    del pair
                    if wd_i8 is None:
                        wd_i8 = unpack_asym_w4a8_to_int8(ds_sub)
                    y = None
                    if wd_i8 is not None:
                        if preq is not None:
                            y = grouped_mm_int8_w8a8_prequant(preq[0], preq[1], wd_i8[0], wd_i8[1], groups)
                        else:
                            y = grouped_mm_int8_w8a8(args_fb, wd_i8[0], wd_i8[1], groups)
                    if y is None:
                        if args_fb is None:
                            args_fb = preq[0].float().mul_(preq[1][:, None]).to(torch.bfloat16)
                        wd_bf = unpack(down.fmt, ds_sub)
                        y = grouped_mm(args_fb, wd_bf, groups, fast=options.fast_grouped_mm)
                        del wd_bf
                    scale = weights[begin + start:begin + stop]
                    acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                    del preq, args_fb, y
                wg_i8 = wd_i8 = None
                continue

        # One oversized expert can span several token tiles. Unpack it
        # only once. Normal groups can release gate weights before down.
        wg = None if fuse_gate else unpack(gate.fmt, gs_sub)
        wd = None
        for sub in range(0, count, limit):
            start = offset + sub
            stop = min(start + limit, offset + count)
            take = idx[start:stop]
            groups = prepare_groups(sizes if sizes is not None else (stop - start,))
            inp = head.index_select(0, take)
            if fuse_gate:
                pair = grouped_mm_int8(inp, gs_sub[0], gs_sub[1], groups, fast=True)
                if stats is not None and not stats.moe_kernel:
                    stats.moe_kernel = "INT8 Triton fused"
            else:
                pair = grouped_mm(inp, wg, groups, fast=options.fast_grouped_mm)
                if stats is not None and not stats.moe_kernel:
                    stats.moe_kernel = f"{gate.fmt} {'Triton BF16' if options.fast_grouped_mm else 'PyTorch BF16'}"
            del inp
            if stop == offset + count:
                del wg
            if fuse_rot:
                args = swiglu7_rotate(pair, fast=True)
            else:
                hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                args = rotate(hidden) if down.rotated else hidden
                del hidden
            del pair
            if fuse_down:
                y = grouped_mm_int8(args, ds_sub[0], ds_sub[1], groups, fast=True)
            else:
                if wd is None:
                    wd = unpack(down.fmt, ds_sub)
                y = grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
            scale = weights[begin + start:begin + stop]
            acc.index_add_(0, take, y.float().mul_(scale[:, None]))
            del args, y
        del wd


def _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, *, limit, stats=None):
    """Upfront all-head routing, in-place rotation, and continuous cross-head BankReader pipelining."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    sort_dtype = torch.int16 if E <= 32767 else torch.int32
    tokens_by_head, weights_by_head, count_rows = [], [], []
    for h in range(H):
        interrupt()
        scores = torch.sigmoid(F.linear(src[:, h].float(), routing[h]))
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

    prequant_head = (
        (
            (gate.fmt == "swiglu_53_convrot" and down.fmt == "lm5_bp_convrot")
            or (gate.fmt == "sn_qtip_l12" and down.fmt == "sn_qtip_l12")
        )
        and options.fast_grouped_mm
        and src.is_cuda
        and can_use_int8_tensor_cores(src.device)
    )
    # Rotate src in place in bounded chunks unless SwiGLU-535 / SN-QTIP-L12 fuses rotate+INT8 quant per head.
    if gate.rotated and not prequant_head:
        for chunk in src.split(options.token_chunk):
            chunk.copy_(rotate(chunk))

    schedule = []
    for h in range(H):
        counts = counts_all[h]
        begin = 0
        had_any = False
        for i in range(0, E, batch):
            lengths = counts[i:i+batch]
            total = sum(lengths)
            if total:
                schedule.append((h, h*E + i, h*E + min(E, i+batch), lengths, begin, begin + total))
                begin += total
                had_any = True
        if not had_any:
            out[:, h].zero_()

    raw_spans = [(lo, hi) for _, lo, hi, _, _, _ in schedule]
    cur_h = -1
    acc = head = tokens = weights = head_q = head_s = None
    events = []
    for (h, lo, hi, lengths, begin, end), (gs, ds) in zip(schedule, reader.batches(raw_spans)):
        if h != cur_h:
            if cur_h >= 0:
                out[:, cur_h].copy_(acc)
                del acc
                head_q = head_s = None
                tokens_by_head[cur_h] = weights_by_head[cur_h] = None
            interrupt()
            cur_h = h
            head = src[:, h]
            head_q = head_s = None
            if prequant_head:
                preq = rotate256_quant_int8(head)
                if preq is not None:
                    head_q, head_s = preq
                else:
                    head = rotate(head)
            tokens = tokens_by_head[h]
            weights = weights_by_head[h]
            acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        if len(events) >= 2:
            events.pop(0).synchronize()
        _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                          options, limit, acc, head_q=head_q, head_s=head_s, stats=stats)
        if reader.pool is not None:
            events.append(torch.cuda.current_stream(src.device).record_event())
        del gs, ds
    if cur_h >= 0:
        out[:, cur_h].copy_(acc)
        del acc
    return out.flatten(1)


def _heads(moe, options, interrupt, reader, src, out, routing, bias, *, limit=None, stats=None):
    """Low-VRAM one-head-at-a-time streaming path; pipelines across heads when VRAM headroom allows."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    if (src.is_cuda and reader.pool is not None and H > 1
            and _cuda_headroom(src.device) >= max(4 * _GIB, rows * 64 * 1024 + 2 * _GIB)):
        triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
        eff_limit = (limit if limit is not None
                     else min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8))))
        return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias,
                                limit=eff_limit, stats=stats)
    if limit is None:
        limit = max(2048, options.token_chunk * 8)
    prequant_head = (
        (
            (gate.fmt == "swiglu_53_convrot" and down.fmt == "lm5_bp_convrot")
            or (gate.fmt == "sn_qtip_l12" and down.fmt == "sn_qtip_l12")
        )
        and options.fast_grouped_mm
        and src.is_cuda
        and can_use_int8_tensor_cores(src.device)
    )
    sort_dtype = torch.int16 if E <= 32767 else torch.int32
    for h in range(H):
        interrupt()
        head = src[:, h]
        scores = torch.sigmoid(F.linear(head.float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.to(sort_dtype).argsort(stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        tokens, weights = (order // moe.top_k).to(torch.int32), weights.flatten()[order]
        del scores, flat, ids, order
        head_q = head_s = None
        if prequant_head:
            preq = rotate256_quant_int8(head)
            if preq is not None:
                head_q, head_s = preq
            elif gate.rotated:
                head = rotate(head)
        elif gate.rotated:
            head = rotate(head)
        acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        spans = [(h*E+i, h*E+min(E, i+batch)) for i in range(0, E, batch) if any(counts[i:i+batch])]
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of GPU staging buffers.
        events = []
        for (lo, hi), (gs, ds) in zip(spans, reader.batches(spans)):
            lengths = counts[lo-h*E:hi-h*E]
            end = begin + sum(lengths)
            if len(events) >= 2:
                events.pop(0).synchronize()
            _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                              options, limit, acc, head_q=head_q, head_s=head_s, stats=stats)
            if reader.pool is not None:
                events.append(torch.cuda.current_stream(src.device).record_event())
            del gs, ds
            begin = end
        out[:, h].copy_(acc)
        del acc, head, head_q, head_s
    return out.flatten(1)


def _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias, *, stats=None):
    """High-VRAM INT8 path: upfront all-head routing, in-place rotation, and cross-head pipelining."""
    triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
    limit = min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8)))
    return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, limit=limit, stats=stats)


def _norm_modality_inplace(norm, x, sizes, token_chunk):
    """Apply RMSNorm in place per modality slice, using fused CUDA RMSNorm when available."""
    w_all = norm.weight.view(norm.num_modality, -1)
    start = 0
    for i, size in enumerate(sizes):
        if not size:
            continue
        sl = slice(start, start + size)
        w = w_all[i if norm.num_modality > 1 else 0]
        if fast_rms_norm(x[sl], w, norm.eps, norm.out_dtype or x.dtype, out=x[sl]) is None:
            for off in range(0, size, token_chunk):
                sub = slice(start + off, start + min(size, off + token_chunk))
                n = sub.stop - sub.start
                counts = [n if j == i else 0 for j in range(len(sizes))]
                x[sub].copy_(norm(x[sub], counts))
        start += size


def _mlp(module, x, ctx, options, interrupt, staging=None, *, on_consumed=None, reader=None, stats=None):
    _norm_modality_inplace(module.pre_norm, x, ctx.sizes, options.token_chunk)
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
    pre_rotated = all(
        p.matrix.fmt == "int8_tensorwise" and p.matrix.rotated
        for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
    )
    if pre_rotated:
        for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
            x[sl].copy_(rotate(x[sl]))
    routed = _experts(module.moe_mlp, module.split_linear(x, options.token_chunk, rotated=pre_rotated),
                      options, interrupt, staging=staging, on_consumed=on_consumed,
                      reader=reader, stats=stats, reuse_input=True)
    routed = module.merge_linear(routed, options.token_chunk)
    shared = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
                  rotated=pre_rotated)
    _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
         add_to=shared, rotated=pre_rotated)
    return routed.add_(shared)


def _mlp_batch(module, x_clips, ctx, options, interrupt, staging=None, *, on_consumed=None,
               reader=None, stats=None):
    """Run MLP across B clips [B, N, C] sharing one single weight/expert stream!

    For MoE layers (97% of MAGI-2 weights), all B * N tokens concatenate into a single
    `_experts` call so every expert weight bank streams from Disk/RAM/VRAM ONCE.
    """
    bsz, n_rows, width = x_clips.shape
    for b in range(bsz):
        _norm_modality_inplace(module.pre_norm, x_clips[b], ctx.sizes, options.token_chunk)
    if isinstance(module, m.MLP):
        out = torch.empty_like(x_clips)
        g, p = module.gate_up_proj.matrix, module.down_proj.matrix
        need_rotate = g.rotated
        fuse_int8_rot = p.fmt == "int8_tensorwise" and p.rotated and options.fast_grouped_mm
        start = 0
        for i, size in enumerate(ctx.sizes):
            if not size:
                continue
            sl = slice(start, start + size)
            n, d = module.gate_up_proj.out_features, module.down_proj.out_features
            left = g.materialize(i * n, (i + 1) * n, x_clips.device)
            right = p.materialize(i * d, (i + 1) * d, x_clips.device)
            for b in range(bsz):
                for a, dst in zip(x_clips[b, sl].split(options.token_chunk), out[b, sl].split(options.token_chunk)):
                    pair = F.linear(rotate(a) if need_rotate else a, left)
                    if fuse_int8_rot:
                        projected = swiglu7_rotate(pair, fast=True)
                        del pair
                    else:
                        h = swiglu7(pair, fast=options.fast_grouped_mm)
                        del pair
                        projected = rotate(h) if p.rotated else h
                        del h
                    torch.mm(projected, right.T, out=dst)
                    del projected
            del left, right
            start += size
        return out

    pre_rotated = all(
        p.matrix.fmt == "int8_tensorwise" and p.matrix.rotated
        for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
    )
    if pre_rotated:
        for b in range(bsz):
            for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                x_clips[b, sl].copy_(rotate(x_clips[b, sl]))

    x_flat = x_clips.reshape(bsz * n_rows, width)
    routed_flat = _experts(
        module.moe_mlp,
        module.split_linear(x_flat, options.token_chunk, rotated=pre_rotated),
        options, interrupt, staging=staging, on_consumed=on_consumed,
        reader=reader, stats=stats, reuse_input=True,
    )
    routed_flat = module.merge_linear(routed_flat, options.token_chunk)
    shared_flat = _ffn(
        x_flat, module.shared_gate_up_proj, module.shared_down_proj, [len(x_flat)], options,
        rotated=pre_rotated,
    )
    routed = routed_flat.view(bsz, n_rows, width)
    shared = shared_flat.view(bsz, n_rows, width)

    # Modality-specific FFN: materialize each modality's weights ONCE across all B clips
    # and add into `shared` before `routed.add_(shared)` to match `_mlp`'s exact addition order.
    g, p = module.modality_gate_up_proj.matrix, module.modality_down_proj.matrix
    need_rotate = g.rotated and not pre_rotated
    fuse_int8_rot = p.fmt == "int8_tensorwise" and p.rotated and options.fast_grouped_mm
    start = 0
    for i, size in enumerate(ctx.sizes):
        if not size:
            continue
        sl = slice(start, start + size)
        n, d = module.modality_gate_up_proj.out_features, module.modality_down_proj.out_features
        left = g.materialize(i * n, (i + 1) * n, x_clips.device)
        right = p.materialize(i * d, (i + 1) * d, x_clips.device)
        for b in range(bsz):
            for a, dst in zip(x_clips[b, sl].split(options.token_chunk), shared[b, sl].split(options.token_chunk)):
                pair = F.linear(rotate(a) if need_rotate else a, left)
                if fuse_int8_rot:
                    projected = swiglu7_rotate(pair, fast=True)
                    del pair
                else:
                    h = swiglu7(pair, fast=options.fast_grouped_mm)
                    del pair
                    projected = rotate(h) if p.rotated else h
                    del h
                dst.add_(torch.mm(projected, right.T))
                del projected
        del left, right
        start += size
    return routed.add_(shared)


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    n_rows = len(x)
    gates = x.new_empty((n_rows, H), dtype=torch.float32)
    q = x.new_empty((n_rows, H, D))
    k = x.new_empty((n_rows, G, D))
    v = torch.empty_like(k)
    is_identity = getattr(ctx, "_is_identity", None)
    if is_identity is None:
        is_identity = bool(torch.equal(ctx.perm, torch.arange(n_rows, device=ctx.perm.device)))
        ctx._is_identity = is_identity
    pre_w = a.pre_norm.weight.view(a.pre_norm.num_modality, -1)
    # Construct Q/K/V directly in sequence order. Holding a second copy of
    # every token's unnormalized QKV is expensive at 720p.
    active = -1
    for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = a.linear_qkv.weight_for(idx, x.device)
            active = idx
        pw = pre_w[kind if a.pre_norm.num_modality > 1 else 0]
        rows = fast_rms_norm(x[sl], pw, a.pre_norm.eps, a.pre_norm.out_dtype or x.dtype)
        if rows is None:
            rows = a.pre_norm(x[sl], sizes)
        gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        raw = F.linear(rotate(rows) if a.linear_qkv.matrix.rotated else rows, w)
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = sl if is_identity else ctx.perm[sl]
        coord = rope[pos]
        q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord)
        k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
    del qr, kr, vr, raw, w, rows
    attended = m.attention_with_sinks(
        q, k, v, a.sinks, ctx.valid, reuse_query=True, exact_start=ctx.audio_start,
    )
    del q, k, v
    # x is scratch owned by this branch. Reuse it for the output projection.
    if (is_identity and a.linear_proj.num_modality == 1
            and not a.linear_proj.matrix.rotated
            and fast_attn_gate_mul_inplace(attended, gates)):
        w = a.linear_proj.weight_for(0, x.device)
        torch.mm(attended.flatten(1), w.T, out=x)
        return x
    active = -1
    for sl, kind, _ in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = a.linear_proj.weight_for(idx, x.device)
            active = idx
        src_att = attended[sl] if is_identity else attended[ctx.perm[sl]]
        part = src_att.float().mul_(gates[sl, :, None]).flatten(1).bfloat16()
        torch.mm(rotate(part) if a.linear_proj.matrix.rotated else part, w.T, out=x[sl])
    return x


def _branch_inputs(branch, s, sizes, token_chunk):
    """Keep the wide projections chunked but batch the independent 4x4 normalizations."""
    rows, streams, width = s.shape
    x = s.new_empty(rows, width)
    post = s.new_empty(rows, streams)
    logits = s.new_empty(rows, streams, streams, dtype=torch.float32)
    use_fast = (streams == 4 and s.is_cuda and s.dtype == torch.bfloat16 and s.is_contiguous())
    if use_fast:
        pre_all = s.new_empty(rows, streams, dtype=torch.float32)
        xn_buf = s.new_empty(min(rows, token_chunk), streams * width, dtype=torch.float32)
        fast_ok = True
        for sl, _, counts in chunks(sizes, token_chunk):
            n = sl.stop - sl.start
            xn = fast_rms_norm(s[sl].view(n, streams * width), None, 1e-6, torch.float32, out=xn_buf[:n])
            if xn is None:
                fast_ok = False
                break
            h = branch.proj(xn, counts) + branch.bias
            pre_s, post_s, res_s = h.split([streams, streams, streams * streams], dim=-1)
            pre_all[sl] = pre_s
            post[sl] = (2 * torch.sigmoid(post_s)).to(s.dtype)
            logits[sl] = res_s.view(n, streams, streams)
        del xn_buf
        if fast_ok and fast_mhc_mix(s, pre_all, x):
            del pre_all
        else:
            del pre_all
            fast_ok = False
        if not fast_ok:
            for sl, _, counts in chunks(sizes, token_chunk):
                post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    else:
        for sl, _, counts in chunks(sizes, token_chunk):
            post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    # Each iteration reduces only the stream axes. Do all 20 in FP32,
    # amortizing dispatch across modalities without enlarging the projections.
    res = s.new_empty(logits.shape)
    for src, dst in zip(logits.split(16384), res.split(16384)):
        dst.copy_(branch.sinkhorn(src))
    return post, res, x


def _open_prefetched_moe_reader(layer, device, options, staging, on_consumed, stats):
    """Open BankReader and start Head-0 disk/RAM prefetch BEFORE Attention executes."""
    if not (isinstance(layer.mlp, m.MoELayer) and options.prefetch and device.type == "cuda"):
        return None
    moe = layer.mlp.moe_mlp
    gate, down = moe.source_W_gate_up, moe.source_W_down
    reader = BankReader(gate, down, device, True, staging=staging, on_consumed=on_consumed, stats=stats)
    reader.__enter__()
    # Kick off async Disk/RAM prefetch for head 0's first expert batch while Attention runs!
    head0_tier = gate.head_tier(0) if hasattr(gate, "head_tier") else "disk"
    if head0_tier != "vram" and moe.num_experts > 0:
        span0 = (0, min(moe.num_experts, options.experts_per_batch))
        reader.prefetch_span(span0)
    return reader


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None,
              *, staging=None, on_consumed=None, stats=None):
    """Update a contiguous, modality-sorted hidden state in place."""
    with safe_open(path, framework="pt", device="cpu") as f:
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        _load(f, layer, f"block.layers.{i}.", hidden.device, cache, source=path, layer_idx=i)
        s = hidden.view(len(hidden), layer.n, -1)
        moe_reader = _open_prefetched_moe_reader(layer, hidden.device, options, staging, on_consumed, stats)
        try:
            for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
                interrupt()
                post, res, x = _branch_inputs(branch, s, ctx.sizes, options.token_chunk)
                out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                       else _mlp(layer.mlp, x, ctx, options, interrupt, staging=staging,
                                 on_consumed=on_consumed, reader=moe_reader, stats=stats))
                del x
                if not fast_mhc_post(s, out, post, res):
                    for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                        s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
                del out, res, post
        finally:
            if moe_reader is not None:
                moe_reader.__exit__(None, None, None)
    return hidden


@torch.inference_mode()
def run_layer_batch(path, i, hiddens, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None,
                    *, staging=None, on_consumed=None, stats=None):
    """Update B contiguous, modality-sorted hidden states [B, N, width] sharing one weight stream.

    Attention runs strictly per clip (zero cross-clip mixing, 1x Attention VRAM), while MoE
    tokens concatenate across all B clips so every expert bank streams ONCE!
    """
    bsz, n_rows, _ = hiddens.shape
    with safe_open(path, framework="pt", device="cpu") as f:
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        _load(f, layer, f"block.layers.{i}.", hiddens.device, cache, source=path, layer_idx=i)
        s_all = hiddens.view(bsz, n_rows, layer.n, -1)
        moe_reader = _open_prefetched_moe_reader(layer, hiddens.device, options, staging, on_consumed, stats)
        try:
            # 1. Attention branch: strictly per clip (no cross-clip attention).
            for b in range(bsz):
                interrupt()
                sb = s_all[b]
                post, res, x = _branch_inputs(layer.mhc_attn, sb, ctx.sizes, options.token_chunk)
                out = _attention(layer.attention, x, rope, ctx, options)
                del x
                if not fast_mhc_post(sb, out, post, res):
                    for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                        sb[sl].copy_(layer.mhc_attn.post(sb[sl], out[sl], post[sl], res[sl]))
                del out, res, post

            # 2. MLP / MoE branch: concatenate across all B clips to share one weight stream.
            posts, ress = [], []
            x_clips = hiddens.new_empty((bsz, n_rows, s_all.shape[-1]))
            for b in range(bsz):
                interrupt()
                post, res, x = _branch_inputs(layer.mhc_mlp, s_all[b], ctx.sizes, options.token_chunk)
                posts.append(post)
                ress.append(res)
                x_clips[b].copy_(x)
                del x
            outs = _mlp_batch(
                layer.mlp, x_clips, ctx, options, interrupt,
                staging=staging, on_consumed=on_consumed, reader=moe_reader, stats=stats,
            )
            del x_clips
            for b in range(bsz):
                sb, out, post, res = s_all[b], outs[b], posts[b], ress[b]
                if not fast_mhc_post(sb, out, post, res):
                    for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                        sb[sl].copy_(layer.mhc_mlp.post(sb[sl], out[sl], post[sl], res[sl]))
            del outs, posts, ress
        finally:
            if moe_reader is not None:
                moe_reader.__exit__(None, None, None)
    return hiddens


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None, *, files=None):
        self.cfg = cfg or config().arch_config
        self.cache = (HostCache(options.ram_cache_gb, options.vram_cache_gb, device)
                      if options.ram_cache_gb or options.vram_cache_gb else None)
        # A model loader can pass inspect_checkpoint's ordered result directly.
        self.files = inspect_checkpoint(root, self.cfg.num_layers) if files is None else list(files)
        if len(self.files) != self.cfg.num_layers + 1:
            raise ValueError(f"Expected MAGI-2 adapters and {self.cfg.num_layers} layer shards")
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        self._device = torch.device(device)
        if self.cache is not None and _unified_memory(device):
            self.cache.reserve_dense(self.files[1:])
        self._staging = PinnedStaging() if (options.prefetch and self._device.type == "cuda") else None
        self._disk_plan = None
        self.last_stats = StreamingStats()
        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    def close(self):
        if self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _maybe_install_stripe_plan(self, layer_files):
        """Plan layer-striped per-head 3-tier placement across all MoE layers on step 1."""
        if (
            self.cache is None
            or self.cache.frozen
            or self.cache.stripe_plan is not None
            or not _stripe_cache_enabled()
        ):
            return
        moe_cfg = getattr(self.cfg, "moe_config", None)
        if moe_cfg is None or len(moe_cfg.moe_layers) < 2 or moe_cfg.num_heads <= 1:
            return
        tier_info = _checkpoint_tier_bytes(layer_files, moe_cfg.moe_layers, moe_cfg.num_heads)
        if tier_info is not None:
            _, _, total_moe_bytes, dense_bytes = tier_info
            self.cache.recalibrate_pinned_for_model(total_moe_bytes + dense_bytes)
        plan = plan_striped_cache(
            layer_files,
            moe_cfg.moe_layers,
            moe_cfg.num_heads,
            self.cache.vram_remaining,
            self.cache.remaining,
            self.cache.pinned_remaining,
            dense_vram_reserved=self.cache.dense_reserved,
        )
        if plan is not None and (plan.vram_heads or plan.pinned_heads or plan.ram_heads):
            self.cache.set_stripe_plan(plan)
            self.last_stats.stripe_enabled = True
            self.last_stats.vram_heads = plan.vram_heads
            self.last_stats.pinned_heads = plan.pinned_heads
            self.last_stats.ram_heads = plan.ram_heads
            self.last_stats.disk_heads = plan.disk_heads

    def _run_layers(self, hidden, rope, ctx, *, batched=False):
        layer_files = self.files[1:]
        self.last_stats.reset_step()
        if self.cache is not None and self.cache.stripe_plan is not None:
            plan = self.cache.stripe_plan
            self.last_stats.stripe_enabled = True
            self.last_stats.vram_heads = plan.vram_heads
            self.last_stats.pinned_heads = plan.pinned_heads
            self.last_stats.ram_heads = plan.ram_heads
            self.last_stats.disk_heads = plan.disk_heads
        # Direct O_DIRECT reads bypass the OS page cache, so buffered readahead only adds contention.
        unified = hidden.is_cuda and _unified_memory(hidden.device)
        direct = hidden.is_cuda and (
            unified
            or (self._staging is not None and bool(layer_files) and _probe_o_direct_file(layer_files[0]))
        )
        warm_enabled = (self.options.prefetch and hidden.is_cuda and supports_readahead()
                        and not direct)
        workers = readahead_workers(hidden.device, self.cache) if warm_enabled else 1
        runner = run_layer_batch if batched else run_layer
        if self._disk_plan is None:
            self._maybe_install_stripe_plan(layer_files)
            step_ranges = [uncached_file_ranges(f) for f in layer_files] if warm_enabled else [[] for _ in layer_files]
            step_bytes = [sum(b - a for a, b in r) for r in step_ranges]
            total_bytes = sum(step_bytes)
            evict_uncached = bool(warm_enabled and total_bytes
                                  and total_bytes > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
            with ShardWarmer(warm_enabled and bool(total_bytes), workers=workers) as warmer:
                if step_ranges and step_ranges[0]:
                    warmer.schedule(layer_files[0], step_ranges[0], current_bytes=0)
                for i, file in enumerate(layer_files):
                    warmer.set_current(file, step_bytes[i])
                    if i + 1 < len(layer_files) and step_ranges[i + 1]:
                        warmer.schedule(layer_files[i + 1], step_ranges[i + 1], current_bytes=step_bytes[i])
                    runner(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                           self.cache, staging=self._staging,
                           on_consumed=warmer.evict_consumed if evict_uncached else None,
                           stats=self.last_stats)
                    # Avoid evicting an uncached tail if there is room for it.
                    fully_cached = (warm_enabled and not evict_uncached and self.cache is not None
                                    and not uncached_file_ranges_for_layer(
                                        file, i, self.cache.tensors, self.cache.stripe_plan))
                    warmer.finish_layer(file, evict=evict_uncached or fully_cached or direct)
                    self.on_layer()
            if self.cache:
                self.cache.frozen = True
            cached_keys = set(self.cache.tensors) if self.cache else None
            stripe_plan = self.cache.stripe_plan if self.cache else None
            self._disk_plan = [
                (r, sum(b - a for a, b in r))
                for r in (
                    uncached_file_ranges_for_layer(f, idx, cached_keys, stripe_plan)
                    for idx, f in enumerate(layer_files)
                )
            ]
            return

        disk_indices = [i for i, (r, _) in enumerate(self._disk_plan) if r]
        total_disk = sum(b for _, b in self._disk_plan)
        evict_uncached = bool(warm_enabled and total_disk
                              and total_disk > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
        with ShardWarmer(warm_enabled and bool(disk_indices), workers=workers) as warmer:
            # Start warming the first uncached shard while cached layers execute.
            if disk_indices:
                u0 = disk_indices[0]
                warmer.schedule(layer_files[u0], self._disk_plan[u0][0], current_bytes=0)
            pos = 0
            for i, file in enumerate(layer_files):
                is_disk = pos < len(disk_indices) and disk_indices[pos] == i
                if is_disk:
                    warmer.set_current(file, self._disk_plan[i][1])
                if is_disk and pos + 1 < len(disk_indices):
                    u_next = disk_indices[pos + 1]
                    warmer.schedule(layer_files[u_next], self._disk_plan[u_next][0],
                                    current_bytes=self._disk_plan[i][1])
                runner(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                       self.cache, staging=self._staging,
                       on_consumed=warmer.evict_consumed if (is_disk and evict_uncached) else None,
                       stats=self.last_stats)
                if is_disk:
                    warmer.finish_layer(file, evict=evict_uncached or direct)
                    pos += 1
                self.on_layer()

    def _embed_single(self, x, text, ctx, time_features, text_projection=None):
        size = self.options.token_chunk
        hidden = x.new_empty(len(x), self.pre.width, dtype=torch.bfloat16)
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            n = sizes[m.TEXT]
            # Each token interval has one modality. Avoid nonzero() and
            # device synchronizations for the two empty modalities.
            if kind == m.TEXT:
                # The 480 MiB projection lives on the host. Transfer once
                # for all prompt chunks, then free it before the first block.
                if text_projection is None:
                    emb = self.pre.text_embedder
                    text_projection = to_device(emb.weight, x.device), to_device(emb.bias, x.device)
                hidden[sl] = F.linear(text[p:p+n].float(), *text_projection)
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                hidden[sl] = emb(x[idx, :emb.in_features].float())
            hidden[sl, :time_features.shape[1]] = time_features[idx]
            p += n
        return hidden, text_projection

    def _decode_single(self, hidden, ctx, dtype):
        size = self.options.token_chunk
        out = hidden.new_zeros((len(hidden), self.post.out_dim), dtype=dtype)
        for sl, kind, _ in chunks(ctx.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden[sl], None, [], 1e-6, torch.float32)
            out[ctx.perm[sl], :linear.out_features] = linear(normed).to(dtype)
        return out

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        ctx = m.ForwardContext(modality, valid)
        rope = self.pre.rope(coords)
        hidden, text_projection = self._embed_single(x, text, ctx, time_features)
        del text_projection
        self._run_layers(hidden, rope, ctx, batched=False)
        return self._decode_single(hidden, ctx, x.dtype)

    @torch.inference_mode()
    def forward_batch(self, xs, text, coords, modality, time_features, valid):
        """Run B clips sharing prompt/layout/conditioning through one shared MoE weight stream."""
        if not xs:
            return []
        if len(xs) == 1:
            return [self(xs[0], text, coords, modality, time_features, valid)]
        ctx = m.ForwardContext(modality, valid)
        rope = self.pre.rope(coords)
        bsz = len(xs)
        n_rows = len(xs[0])
        hiddens = xs[0].new_empty((bsz, n_rows, self.pre.width), dtype=torch.bfloat16)
        text_projection = None
        for b, xb in enumerate(xs):
            tf = time_features[b] if isinstance(time_features, (list, tuple)) else time_features
            hb, text_projection = self._embed_single(xb, text, ctx, tf, text_projection=text_projection)
            hiddens[b].copy_(hb)
            del hb
        del text_projection
        self._run_layers(hiddens, rope, ctx, batched=True)
        return [self._decode_single(hiddens[b], ctx, xs[b].dtype) for b in range(bsz)]
