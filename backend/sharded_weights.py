"""Rank-sharded MAGI-2 weight loader, 3-tier cache (VRAM -> Pinned -> Pageable), and async prefetcher.

For world_size W in {1, 2, 4, 8}:
- Every rank r ONLY loads, caches, and streams experts [r * local_E : (r + 1) * local_E]
  of W_gate_up and W_down (1/W of the 464B routed MoE weights).
- Supports all 5 MAGI-2 formats: nvfp4, int8_tensorwise (INT8-ConvRot),
  convrot_w4a4, asym_w4a8_int8, and bf16.
- LayerMoEPrefetcher schedules async H2D transfers strictly during pure-compute Attention
  (never overlapping NCCL PCIe collectives).
Importing this module never initializes CUDA.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open

from .weights import (
    AUX,
    _GIB,
    _LIBC_MEMCPY,
    _LIBC_PREAD,
    _MIN_CACHE_BYTES,
    _cuda_headroom,
    _host_headroom,
    _tensor_offsets,
    unpack,
)

log = logging.getLogger(__name__)


def detect_checkpoint_format(files: list[Path]) -> str:
    """Inspect shard metadata (without reading large weight payloads) to identify checkpoint format."""
    for path in files[1:] if len(files) > 1 else files:
        try:
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = list(f.keys())
                for preferred in (".W_gate_up.comfy_quant", ".comfy_quant"):
                    for k in keys:
                        if k.endswith(preferred):
                            cfg = json.loads(bytes(f.get_tensor(k).tolist()))
                            fmt = cfg.get("format")
                            if fmt in AUX:
                                return fmt
                return "bf16"
        except (OSError, ValueError, KeyError):
            continue
    return "bf16"


def _read_slice(handle, key: str, expert_slice: Optional[tuple[int, int]] = None) -> torch.Tensor:
    """Read full tensor or only [lo:hi] slice along dim 0 without loading other ranks' experts."""
    if expert_slice is None:
        return handle.get_tensor(key)
    lo, hi = expert_slice
    sl = handle.get_slice(key)
    return sl[lo:hi].contiguous()


class ShardedHostCache:
    """Per-rank tiered cache: GPU VRAM -> Pinned Host RAM -> Pageable Host RAM."""

    def __init__(
        self,
        device: torch.device,
        *,
        vram_gb: float = 0.0,
        pinned_ram_gb: float = 0.0,
        ram_gb: float = 0.0,
        moe_vram_priority: bool = True,
        moe_only_host: bool = False,
        vram_reserve_gb: float = 4.5,
    ) -> None:
        self.device = torch.device(device)
        self.moe_vram_priority = moe_vram_priority
        self.moe_only_host = moe_only_host
        self.vram_remaining = 0
        if vram_gb > 0 and self.device.type == "cuda":
            headroom = max(0, _cuda_headroom(self.device) - int(vram_reserve_gb * _GIB))
            self.vram_remaining = int(min(vram_gb * _GIB, headroom))
        self.pinned_remaining = int(max(0.0, pinned_ram_gb) * _GIB)
        self.ram_remaining = int(max(0.0, ram_gb) * _GIB)

        self.tensors: dict[tuple, torch.Tensor] = {}
        self.frozen = False
        self.vram_used = 0
        self.pinned_used = 0
        self.ram_used = 0

    def used_gib(self) -> tuple[float, float, float]:
        """Return (vram_gib, pinned_ram_gib, pageable_ram_gib)."""
        return self.vram_used / _GIB, self.pinned_used / _GIB, self.ram_used / _GIB

    def clear(self) -> None:
        self.tensors.clear()
        self.vram_used = self.pinned_used = self.ram_used = 0
        self.vram_remaining = self.pinned_remaining = self.ram_remaining = 0

    def get(
        self,
        handle,
        key: str,
        *,
        expert_slice: Optional[tuple[int, int]] = None,
        is_moe_bank: bool = False,
    ) -> torch.Tensor:
        ckey = (key, expert_slice)
        cached = self.tensors.get(ckey)
        if cached is not None:
            return cached

        if not self.frozen:
            value = _read_slice(handle, key, expert_slice)
            nb = value.nbytes
            if not is_moe_bank and (self.moe_only_host or nb < _MIN_CACHE_BYTES):
                return value

            allow_vram = (not self.moe_vram_priority) or is_moe_bank
            if allow_vram and nb <= self.vram_remaining:
                try:
                    gpu_t = value.to(self.device)
                    self.tensors[ckey] = gpu_t
                    self.vram_remaining -= nb
                    self.vram_used += nb
                    return gpu_t
                except torch.cuda.OutOfMemoryError:
                    self.vram_remaining = 0
                    log.warning("MAGI-2 rank cache on %s reached VRAM ceiling at %.2f GiB",
                                self.device, self.vram_used / _GIB)

            if nb <= self.pinned_remaining:
                if _host_headroom() < nb:
                    self.pinned_remaining = 0
                    self.ram_remaining = 0
                    log.warning("MAGI-2 stopping host cache growth on %s to preserve free RAM", self.device)
                    return value
                try:
                    pin_t = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
                    if _LIBC_MEMCPY is not None and value.is_contiguous():
                        _LIBC_MEMCPY(pin_t.data_ptr(), value.data_ptr(), nb)
                    else:
                        pin_t.copy_(value)
                    self.tensors[ckey] = pin_t
                    self.pinned_remaining -= nb
                    self.pinned_used += nb
                    return pin_t
                except (RuntimeError, MemoryError) as exc:
                    self.pinned_remaining = 0
                    log.warning("MAGI-2 pinned host RAM ceiling reached at %.2f GiB: %s",
                                self.pinned_used / _GIB, exc)

            if nb <= self.ram_remaining:
                if _host_headroom() < nb:
                    self.ram_remaining = 0
                    log.warning("MAGI-2 stopping host cache growth on %s to preserve free RAM", self.device)
                    return value
                ram_t = torch.empty(value.shape, dtype=value.dtype, device="cpu")
                if _LIBC_MEMCPY is not None and value.is_contiguous():
                    _LIBC_MEMCPY(ram_t.data_ptr(), value.data_ptr(), nb)
                else:
                    ram_t.copy_(value)
                self.tensors[ckey] = ram_t
                self.ram_remaining -= nb
                self.ram_used += nb
                return ram_t

            return value

        if expert_slice is None:
            return handle.get_tensor(key)
        return _read_slice(handle, key, expert_slice)


class ShardedMatrix:
    """Quantized matrix or rank-sharded 3D expert bank."""

    def __init__(
        self,
        handle,
        key: str,
        shape: tuple[int, ...],
        cache: Optional[ShardedHostCache] = None,
        *,
        source: Optional[Path] = None,
        expert_slice: Optional[tuple[int, int]] = None,
    ) -> None:
        self.full_shape = tuple(shape)
        self.bank = len(shape) == 3
        self.expert_slice = expert_slice if self.bank else None
        if self.expert_slice is not None:
            lo, hi = self.expert_slice
            self.shape = (hi - lo, shape[1], shape[2])
        else:
            self.shape = self.full_shape

        prefix = key if self.bank else key.removesuffix(".weight")
        meta = prefix + ".comfy_quant"
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != self.full_shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]

        self.parts: list[torch.Tensor] = []
        for i, name in enumerate(names):
            shared = (self.fmt == "asym_w4a8_int8" and i == 3) or (
                self.fmt == "nvfp4" and i == 2 and not self.bank
            )
            sl = None if shared else self.expert_slice
            if cache is not None:
                t = cache.get(handle, name, expert_slice=sl, is_moe_bank=self.bank)
            else:
                t = _read_slice(handle, name, sl)
            self.parts.append(t)

        # Match tiny auxiliary scale tensors to the primary weight tensor's tier so
        # LayerMoEPrefetcher sees all_on_device / all_pinned = True with zero stalls.
        if len(self.parts) > 1:
            p0 = self.parts[0]
            if p0.is_cuda:
                self.parts = [t if t.is_cuda else t.to(p0.device) for t in self.parts]
            elif p0.is_pinned():
                self.parts = [
                    t if (t.is_cuda or t.is_pinned()) else t.pin_memory()
                    for t in self.parts
                ]
            elif cache is not None and cache.device.type == "cuda":
                self.parts = [
                    t.pin_memory() if (t.device.type == "cpu" and not t.is_pinned() and t.nbytes <= 65536) else t
                    for t in self.parts
                ]

        packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8")
        expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}, got {tuple(self.parts[0].shape)}")
        self.rotated = self.fmt in ("convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8")

        self._file_parts = None
        if source is not None and self.bank and _LIBC_PREAD is not None:
            path = Path(source)
            try:
                st = path.stat()
                offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
            except OSError:
                offsets = None
            if offsets:
                lo_e = self.expert_slice[0] if self.expert_slice is not None else 0
                full_e = self.full_shape[0]
                cached_keys = cache.tensors if cache is not None else {}
                specs = []
                any_file = False
                for i, (name, t) in enumerate(zip(names, self.parts)):
                    shared = self.fmt == "asym_w4a8_int8" and i == 3
                    ckey = (name, None if shared else self.expert_slice)
                    if (
                        ckey not in cached_keys
                        and isinstance(t, torch.Tensor)
                        and t.device.type == "cpu"
                        and not t.is_pinned()
                        and t.is_contiguous()
                        and t.nbytes
                        and name in offsets
                    ):
                        a, b = offsets[name]
                        if shared and (b - a == t.nbytes):
                            specs.append((str(path), a, 0, True))
                            any_file = True
                            continue
                        if not shared and (b - a) % full_e == 0:
                            row_bytes = (b - a) // full_e
                            if row_bytes * self.shape[0] == t.nbytes:
                                specs.append((str(path), a + lo_e * row_bytes, row_bytes, False))
                                any_file = True
                                continue
                    specs.append(None)
                if any_file:
                    self._file_parts = tuple(specs)

    @property
    def all_on_device(self) -> bool:
        return all(t.is_cuda for t in self.parts)

    @property
    def all_pinned(self) -> bool:
        return all(t.is_cuda or t.is_pinned() for t in self.parts)

    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.parts)

    def read_file_specs(self, begin: int, end: int):
        if self._file_parts is None:
            return None
        out = []
        for spec, t in zip(self._file_parts, self.parts):
            if spec is None:
                out.append(None)
            else:
                path_str, base_off, row_bytes, shared = spec
                if shared:
                    out.append((path_str, base_off, t.nbytes))
                else:
                    out.append((path_str, base_off + begin * row_bytes, (end - begin) * row_bytes))
        return out

    def read(self, begin: int, end: int, pin: bool = False) -> list[torch.Tensor]:
        result = []
        for i, t in enumerate(self.parts):
            shared = (self.fmt == "asym_w4a8_int8" and i == 3) or (
                self.fmt == "nvfp4" and i == 2 and not self.bank
            )
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin and part.device.type == "cpu" and not part.is_pinned() else part)
        return result

    def materialize(self, start: int, end: int, device: torch.device) -> torch.Tensor:
        k = self.shape[-1]
        rows = max(128, (32 * 1024**2 // k // 128) * 128)
        if end - start <= rows:
            data = [v.to(device, non_blocking=v.is_pinned()) for v in self.read(start, end)]
            return unpack(self.fmt, data)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [v.to(device, non_blocking=v.is_pinned()) for v in self.read(pos, stop)]
            out[pos - start : stop - start].copy_(unpack(self.fmt, data))
        return out


class LayerMoEPrefetcher:
    """Asynchronously prefetches a rank's local MoE banks onto GPU strictly during pure-compute Attention."""

    def __init__(
        self,
        gate: ShardedMatrix,
        down: ShardedMatrix,
        device: torch.device,
        copy_stream: Optional[torch.cuda.Stream],
        *,
        max_prefetch_bytes: int = int(2.2 * _GIB),
    ) -> None:
        self.gate = gate
        self.down = down
        self.device = torch.device(device)
        self.copy_stream = copy_stream
        self.max_prefetch_bytes = max_prefetch_bytes
        self._gpu_gate: Optional[list[torch.Tensor]] = None
        self._gpu_down: Optional[list[torch.Tensor]] = None
        self._ready_event: Optional[torch.cuda.Event] = None
        self._whole_prefetched = False

    def start(self) -> bool:
        if self.gate.all_on_device and self.down.all_on_device:
            self._gpu_gate = self.gate.parts
            self._gpu_down = self.down.parts
            self._whole_prefetched = True
            return True
        if self.copy_stream is None or self.device.type != "cuda":
            return False
        total = self.gate.nbytes() + self.down.nbytes()
        if total > self.max_prefetch_bytes:
            return False
        if not (self.gate.all_pinned and self.down.all_pinned):
            return False
        with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
            self._gpu_gate = [t.to(self.device, non_blocking=True) for t in self.gate.parts]
            self._gpu_down = [t.to(self.device, non_blocking=True) for t in self.down.parts]
            self._ready_event = self.copy_stream.record_event()
        self._whole_prefetched = True
        return True

    @property
    def is_whole_ready(self) -> bool:
        return self._whole_prefetched

    def wait_and_get(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if self._ready_event is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            compute_stream.wait_event(self._ready_event)
            for t in (*self._gpu_gate, *self._gpu_down):
                if t.is_cuda:
                    t.record_stream(compute_stream)
            self._ready_event = None
        return self._gpu_gate, self._gpu_down

    def release(self) -> None:
        if not (self.gate.all_on_device and self.down.all_on_device):
            self._gpu_gate = None
            self._gpu_down = None
        self._ready_event = None
        self._whole_prefetched = False


def rank_uncached_file_ranges(
    path: Path,
    rank: int,
    world_size: int,
    cached_keys: Optional[set] = None,
    *,
    min_gap: int = 4 * 1024**2,
    min_bytes: int = 32 * 1024**2,
) -> list[tuple[int, int]]:
    """Compute byte ranges in a shard that THIS rank actually needs from disk (1/W of MoE banks)."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return []
    if st.st_size < min_bytes:
        return []
    offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
    if not offsets:
        return [(0, st.st_size)] if rank == 0 else []

    spans = []
    for key, (a, b) in offsets.items():
        if b <= a:
            continue
        is_bank = (".W_gate_up." in key or ".W_down." in key or key.endswith((".W_gate_up", ".W_down")))
        is_shared_aux = key.endswith((".comfy_quant", ".weight_codebook"))
        if is_bank and not is_shared_aux and world_size > 1:
            if cached_keys is not None and any(k[0] == key for k in cached_keys):
                continue
            total = b - a
            lo = a + (total * rank) // world_size
            hi = a + (total * (rank + 1)) // world_size
            spans.append((lo, hi))
        else:
            if rank == 0:
                if cached_keys is not None and (key, None) in cached_keys:
                    continue
                spans.append((a, b))

    if sum(b - a for a, b in spans) < min_bytes:
        return []
    spans.sort()
    merged = [spans[0]]
    for a, b in spans[1:]:
        pa, pb = merged[-1]
        if a <= pb + min_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged
