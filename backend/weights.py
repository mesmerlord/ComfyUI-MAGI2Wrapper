"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import ctypes
import errno
import json
import logging
import math
import mmap
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .unpack import fast_unpack
from .winread import (
    ENABLED as _WIN_READ_ENABLED,
    WIN_READ_MIN_BYTES,
    WindowsReadPool,
    win_read_chunk_bytes,
    win_read_threads,
)

_GIB = 1024**3
_MIN_CACHE_BYTES = 1024**2
_WARM_CHUNK_BYTES = 8 * 1024**2
_WARM_LOOKAHEAD_CHUNKS = 4
_MIN_WARM_BYTES = 64 * 1024**2
_WARM_RESERVE_BYTES = 2 * _GIB
_EVICT_RESERVE_BYTES = 4 * _GIB
_DIRECT_BLOCK = 4096
_DIRECT_CHUNK_BYTES = 4 * 1024**2
_DIRECT_SCRATCH_MAX_BYTES = 64 * 1024**2
_BANK_BYTES = 128 * 1024**2  # Expert banks are larger than this, dense weights smaller.
_PROGRESSIVE_EVICT_BYTES = 512 * 1024**2
# PyTorch's CachingHostAllocator rounds pin_memory=True allocations up to powers
# of 2 (~1.5x-1.7x physical shmem overhead). Bound automatic pinned caching so
# power-of-2 bloat never triggers host OOM, swap, or premature cache freeze;
# remaining host cache spills cleanly into pageable RAM (1.0x physical) instead of Disk.
_PINNED_BUDGET_FRAC = 0.65
_PINNED_PHYS_OVERHEAD = 0.70  # extra physical bytes per logical pinned byte (worst-case 1.70x)


def _pinned_alloc_bytes(nbytes):
    """Power-of-2 physical size reserved by PyTorch's CachingHostAllocator."""
    n = int(nbytes)
    if n <= 0:
        return 0
    return 1 << (n - 1).bit_length()


def _auto_pinned_cap(ram_budget_bytes, *, target_host_bytes=None, headroom_bytes=None):
    """Safe automatic page-locked RAM cap accounting for power-of-2 allocator bloat.

    Ensures both:
      1) logical pinned bytes <= 0.65x of the host RAM budget, and
      2) worst-case physical RAM (`target_host + 0.70 * pinned`) stays within
         available host headroom, leaving the remainder of the host cache in
         pageable RAM (1.0x physical) rather than spilling to Disk or OOM.
    """
    budget = max(0, int(ram_budget_bytes))
    if budget <= 0:
        return 0
    headroom = _host_headroom() if headroom_bytes is None else max(0, int(headroom_bytes))
    target = budget if target_host_bytes is None else min(budget, max(0, int(target_host_bytes)))
    margin = min(2 * _GIB, headroom // 16)
    spare_for_bloat = max(0, headroom - margin - target)
    phys_cap = int(spare_for_bloat / _PINNED_PHYS_OVERHEAD)
    frac_cap = int(budget * _PINNED_BUDGET_FRAC)
    return max(0, min(budget, frac_cap, phys_cap))


def _o_direct_mode():
    """Return 'auto', '1', or '0' from MAGI2_O_DIRECT (default: 'auto')."""
    raw = os.environ.get("MAGI2_O_DIRECT", "auto").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return "0"
    if raw in ("1", "true", "on", "yes"):
        return "1"
    return "auto"


def _stripe_cache_enabled():
    """Return True when per-head layer-striped 3-tier cache placement is enabled."""
    raw = os.environ.get("MAGI2_STRIPE_CACHE", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _pinned_cache_enabled():
    """Return True when page-locked HostCache allocation is enabled."""
    raw = os.environ.get("MAGI2_PINNED_CACHE", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _direct_io_workers():
    """Worker thread count for chunked aligned pread (default 8-12 capped by effective CPUs)."""
    raw = os.environ.get("MAGI2_DIRECT_WORKERS", "").strip()
    if raw:
        try:
            return max(1, min(32, int(raw)))
        except ValueError:
            pass
    cores = _effective_cpu_count()
    if cores >= 12:
        return 12
    if cores >= 8:
        return 8
    return max(2, cores)


def _evict_fd_range(fd, offset, length):
    """Best-effort POSIX_FADV_DONTNEED on an open descriptor for buffered fallback reads."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None or length <= 0:
        return
    try:
        fadvise(fd, offset, length, dontneed)
    except OSError:
        pass


def _container_available(root=Path("/sys/fs/cgroup"), *, for_readahead=False):
    """Bound cache growth by the pod's memory limit, including reclaimable cache."""
    if not root.is_dir():
        return None
    try:
        # Docker with a private cgroup namespace exposes this process's limits
        # at the mount root. Honour v1 mounts on older Linux hosts as well.
        if (root / "memory.max").is_file():
            limit = (root / "memory.max").read_text().strip()
            if limit == "max":
                return None
            used = int((root / "memory.current").read_text())
            reclaimable = "inactive_file"
        else:
            root = root / "memory"
            limit = (root / "memory.limit_in_bytes").read_text()
            used = int((root / "memory.usage_in_bytes").read_text())
            reclaimable = "total_inactive_file"
        stats = dict(row.split() for row in (root / "memory.stat").read_text().splitlines())
        file_bytes = int(stats.get(reclaimable, 0))
        # Only the read-ahead budget subtracts the current shard explicitly.
        # Its pages can already have moved from inactive to active on first use.
        if for_readahead:
            file_bytes += int(stats.get(reclaimable.replace("inactive", "active"), 0))
        return max(0, int(limit) - used + min(used, file_bytes))
    except (OSError, ValueError):
        return None


def _available_ram(*, for_readahead=False):
    import psutil
    available = psutil.virtual_memory().available
    pod = _container_available(for_readahead=for_readahead)
    return min(available, pod) if pod is not None else available


def _readahead_capacity():
    return _available_ram(for_readahead=True)


def supports_readahead():
    # Keep ordinary expert prefetch on every platform. The extra disk readers
    # depend on Linux file-cache accounting and eviction hints.
    return sys.platform.startswith("linux") and hasattr(os, "posix_fadvise")


def _load_libc_io():
    """Return (pread_fn, memcpy_fn) for GIL-releasing host staging without OpenMP contention."""
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, None
    try:
        if sys.platform == "win32":
            return None, ctypes.memmove
        libc = ctypes.CDLL(None, use_errno=True)
        mc = getattr(libc, "memcpy", None)
        if mc is not None:
            mc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            mc.restype = ctypes.c_void_p
        pr = getattr(libc, "pread", None)
        if pr is not None:
            pr.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            pr.restype = ctypes.c_ssize_t
        return pr, mc
    except OSError:
        return None, None


_LIBC_PREAD, _LIBC_MEMCPY = _load_libc_io()
_PARALLEL_COPY_MIN_BYTES = 2 * 1024**2


def _cgroup_cpu_quota(root=Path("/sys/fs/cgroup")):
    """Return effective CPU ceiling from Linux cgroup v2/v1 quota, or None if uncapped."""
    if not root.is_dir():
        return None
    try:
        v2 = root / "cpu.max"
        if v2.is_file():
            parts = v2.read_text().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
            return None
        q_file = root / "cpu" / "cpu.cfs_quota_us"
        p_file = root / "cpu" / "cpu.cfs_period_us"
        if q_file.is_file() and p_file.is_file():
            quota = int(q_file.read_text().strip())
            period = int(p_file.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def _effective_cpu_count():
    """Return usable CPU count respecting both affinity masks and Linux cgroup CPU quotas."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota is not None:
        cores = min(cores, quota)
    return max(1, int(cores))


def _staging_copy_workers():
    """Bound host-to-pinned copy threads to avoid OpenMP/cgroup CFS throttling."""
    return max(1, min(6, _effective_cpu_count() // 2 or 1))


def _pread_exact(fd, dst_ptr, nbytes, offset):
    done = 0
    while done < nbytes:
        r = _LIBC_PREAD(fd, dst_ptr + done, nbytes - done, offset + done)
        if r > 0:
            done += r
        elif r < 0 and ctypes.get_errno() == errno.EINTR:
            continue
        else:
            raise OSError(ctypes.get_errno() or errno.EIO, "Short or failed pread")


def _pread_direct(fd, dst_ptr, nbytes, offset):
    """O_DIRECT read of at least `nbytes`. `dst_ptr` and `offset` are block
    aligned and the buffer has room for the last block to be read whole."""
    want = -(-nbytes // _DIRECT_BLOCK) * _DIRECT_BLOCK
    done = 0
    while done < nbytes:
        ctypes.set_errno(0)
        r = _LIBC_PREAD(fd, dst_ptr + done, want - done, offset + done)
        if r > 0:
            done += r
        elif r < 0 and ctypes.get_errno() == errno.EINTR:
            continue
        else:
            err = ctypes.get_errno() if r < 0 else errno.EIO
            raise OSError(err or errno.EIO, "Short or failed direct pread")


def _probe_o_direct_file(path):
    """Return True if `path` supports Linux O_DIRECT aligned reads."""
    if _o_direct_mode() == "0" or not hasattr(os, "O_DIRECT") or _LIBC_PREAD is None:
        return False
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY | os.O_DIRECT)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if st.st_size == 0:
            return True
        mm = mmap.mmap(-1, _DIRECT_BLOCK)
        try:
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            _pread_direct(fd, ptr, min(st.st_size, _DIRECT_BLOCK), 0)
            return True
        except OSError:
            return False
        finally:
            mm.close()
    except OSError:
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


class DirectAlignedReader:
    """Multi-threaded 4 KiB-aligned O_DIRECT pread reader with automatic fallback.

    Reads arbitrary (even unaligned) byte ranges from safetensors shards using
    4 KiB-aligned offsets/lengths into page-aligned anonymous ``mmap`` buffers
    (or directly into a caller-provided 4 KiB-aligned pinned buffer) across
    multiple worker threads (4 MiB chunks).

    Automatically and silently falls back to multi-threaded buffered ``pread`` +
    ``POSIX_FADV_DONTNEED`` (or standard file I/O on Windows) when ``O_DIRECT``
    is unavailable or rejected (e.g. tmpfs, overlayfs, FUSE, Windows, macOS),
    guaranteeing bit-exact byte equality in every mode.
    """

    def __init__(self, path, *, mode=None, workers=None, chunk_bytes=_DIRECT_CHUNK_BYTES,
                 block_size=_DIRECT_BLOCK, pool=None):
        self.path = Path(path)
        self.block_size = int(block_size)
        self.chunk_bytes = max(self.block_size, (int(chunk_bytes) // self.block_size) * self.block_size)
        self.mode = _o_direct_mode() if mode is None else str(mode).strip().lower()
        if self.mode in ("false", "off", "no"):
            self.mode = "0"
        elif self.mode in ("true", "on", "yes"):
            self.mode = "1"
        self.workers = _direct_io_workers() if workers is None else max(1, int(workers))
        self._external_pool = pool is not None
        self._pool = pool
        self._lock = threading.Lock()
        self._scratch_lock = threading.Lock()
        self._scratch_mm = None
        self._scratch_cap = 0
        self._scratch_ptr = 0
        self._fd = None
        self._file = None
        self.direct_active = False
        self.bytes_read = 0
        self._open()

    def _open(self):
        path_str = os.fspath(self.path)
        want_direct = (
            self.mode != "0"
            and hasattr(os, "O_DIRECT")
            and _LIBC_PREAD is not None
        )
        if want_direct:
            try:
                self._fd = os.open(path_str, os.O_RDONLY | os.O_DIRECT)
                self.direct_active = True
                return
            except OSError:
                self._fd = None
                self.direct_active = False
        if _LIBC_PREAD is not None and sys.platform != "win32":
            self._fd = os.open(path_str, os.O_RDONLY)
            self.direct_active = False
        else:
            self._file = open(path_str, "rb")
            self.direct_active = False

    def _downgrade_to_buffered(self):
        """Reopen without O_DIRECT when a filesystem rejects aligned pread (e.g. EINVAL on FUSE/tmpfs)."""
        with self._lock:
            if not self.direct_active:
                return
            old_fd = self._fd
            self._fd = os.open(os.fspath(self.path), os.O_RDONLY)
            self.direct_active = False
            if old_fd is not None:
                try:
                    os.close(old_fd)
                except OSError:
                    pass

    def _get_pool(self):
        if self.workers <= 1:
            return None
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="magi-dio")
        return self._pool

    def __enter__(self):
        return self

    def close(self):
        if not self._external_pool and self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        with self._scratch_lock:
            if self._scratch_mm is not None:
                try:
                    self._scratch_mm.close()
                except OSError:
                    pass
                self._scratch_mm = None
                self._scratch_cap = 0
                self._scratch_ptr = 0
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None

    def __exit__(self, *exc):
        self.close()

    def _read_chunks_into_ptr(self, dst_ptr, nbytes, offset, *, direct):
        """Read `nbytes` starting at `offset` into `dst_ptr` using chunked parallel pread."""
        fd = self._fd
        fn = _pread_direct if direct else _pread_exact
        pool = self._get_pool() if nbytes > self.chunk_bytes else None
        if pool is None:
            fn(fd, dst_ptr, nbytes, offset)
            return
        futs = []
        off = 0
        ch = self.chunk_bytes
        while off < nbytes:
            sz = min(ch, nbytes - off)
            futs.append(pool.submit(fn, fd, dst_ptr + off, sz, offset + off))
            off += sz
        first_err = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def read_into_aligned_ptr(self, offset, nbytes, window_ptr, lead):
        """Read into a caller-provided block-aligned buffer `window_ptr` where data starts at `lead`.

        Caller guarantees `window_ptr % block_size == 0`, `lead == offset % block_size`,
        and buffer capacity >= ceil((lead + nbytes) / block_size) * block_size.
        """
        if nbytes <= 0:
            return
        if self._fd is None:
            raise OSError(errno.EBADF, "DirectAlignedReader fd unavailable")
        aligned_off = offset - lead
        need = lead + nbytes
        if self.direct_active:
            try:
                self._read_chunks_into_ptr(window_ptr, need, aligned_off, direct=True)
                self.bytes_read += nbytes
                return
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                    raise
                self._downgrade_to_buffered()
        # Buffered fallback: read exact [offset, offset + nbytes) straight to window_ptr + lead.
        self._read_chunks_into_ptr(window_ptr + lead, nbytes, offset, direct=False)
        _evict_fd_range(self._fd, aligned_off, -(-need // self.block_size) * self.block_size)
        self.bytes_read += nbytes

    def _ensure_scratch_locked(self, want_bytes):
        """Return (ptr, cap) for a persistent 4 KiB-aligned anonymous mmap buffer (bounded <= 64 MiB)."""
        blk = self.block_size
        aligned_want = -(-max(64 * 1024, int(want_bytes)) // blk) * blk
        target = min(_DIRECT_SCRATCH_MAX_BYTES, aligned_want)
        if self._scratch_mm is None or self._scratch_cap < target:
            if self._scratch_mm is not None:
                self._scratch_mm.close()
                self._scratch_mm = None
                self._scratch_cap = 0
                self._scratch_ptr = 0
            mm = mmap.mmap(-1, target)
            self._scratch_mm = mm
            self._scratch_cap = target
            self._scratch_ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        return self._scratch_ptr, self._scratch_cap

    def _copy_ptr(self, dst_ptr, src_ptr, nbytes):
        """Copy `nbytes` between host pointers using parallel C memcpy for multi-MiB transfers."""
        if _LIBC_MEMCPY is None:
            ctypes.memmove(dst_ptr, src_ptr, nbytes)
            return
        pool = self._get_pool() if nbytes >= _PARALLEL_COPY_MIN_BYTES else None
        if pool is None:
            _LIBC_MEMCPY(dst_ptr, src_ptr, nbytes)
            return
        nw = max(1, min(self.workers, _staging_copy_workers()))
        if nw <= 1:
            _LIBC_MEMCPY(dst_ptr, src_ptr, nbytes)
            return
        ch = ((nbytes + nw - 1) // nw + 4095) & ~4095
        futs = []
        o = 0
        while o < nbytes:
            sz = min(ch, nbytes - o)
            futs.append(pool.submit(_LIBC_MEMCPY, dst_ptr + o, src_ptr + o, sz))
            o += sz
        for fut in futs:
            fut.result()

    def read_into_ptr(self, offset, nbytes, dst_ptr):
        """Read exact `[offset, offset + nbytes)` into an arbitrary-alignment host memory pointer."""
        if nbytes <= 0:
            return
        if self._fd is None:
            # Windows / non-libc fallback using Python file I/O.
            with self._lock:
                self._file.seek(offset)
                buf = (ctypes.c_char * nbytes).from_address(dst_ptr)
                mv = memoryview(buf)
                done = 0
                while done < nbytes:
                    r = self._file.readinto(mv[done:])
                    if not r:
                        raise OSError(errno.EIO, "Short read")
                    done += r
            self.bytes_read += nbytes
            return

        blk = self.block_size
        done = 0
        if self.direct_active:
            # Reuse a persistent 4 KiB-aligned scratch mmap (<= 64 MiB, zero per-read mmap/munmap
            # TLB shootdowns or cgroup page-fault storms) and copy into dst_ptr.
            with self._scratch_lock:
                if self.direct_active:
                    # Reserve worst-case lead (blk) so varying byte offsets for the same tensor
                    # size never trigger a +4 KiB scratch re-mmap.
                    first_need = -(-(nbytes + blk) // blk) * blk
                    scratch_ptr, cap = self._ensure_scratch_locked(first_need)
                    while done < nbytes:
                        cur_off = offset + done
                        cur_lead = cur_off % blk
                        max_take = cap - cur_lead
                        # Ensure aligned_len = ceil((cur_lead + cur_take) / blk) * blk <= cap.
                        max_take = min(max_take, ((cap - cur_lead) // blk) * blk if (cap - cur_lead) >= blk else max_take)
                        cur_take = min(nbytes - done, max_take)
                        cur_need = cur_lead + cur_take
                        if -(-cur_need // blk) * blk > cap:
                            cur_take = cap - blk
                            cur_need = cur_lead + cur_take
                        try:
                            self._read_chunks_into_ptr(scratch_ptr, cur_need, cur_off - cur_lead, direct=True)
                        except OSError as exc:
                            if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                                raise
                            self._downgrade_to_buffered()
                            break
                        self._copy_ptr(dst_ptr + done, scratch_ptr + cur_lead, cur_take)
                        done += cur_take
                    if done == nbytes:
                        self.bytes_read += nbytes
                        return

        # Buffered multi-threaded pread + DONTNEED eviction for any remaining bytes.
        rem = nbytes - done
        cur_off = offset + done
        cur_lead = cur_off % blk
        aligned_off = cur_off - cur_lead
        aligned_len = -(-(cur_lead + rem) // blk) * blk
        self._read_chunks_into_ptr(dst_ptr + done, rem, cur_off, direct=False)
        _evict_fd_range(self._fd, aligned_off, aligned_len)
        self.bytes_read += nbytes

    def read_bytes(self, offset, nbytes):
        """Read exact `[offset, offset + nbytes)` as `bytes`."""
        if nbytes <= 0:
            return b""
        buf = bytearray(nbytes)
        arr = (ctypes.c_char * nbytes).from_buffer(buf)
        self.read_into_ptr(offset, nbytes, ctypes.addressof(arr))
        return bytes(buf)

    def read_into_tensor(self, offset, dst):
        """Read exact `dst.nbytes` bytes at `offset` into contiguous CPU tensor `dst`."""
        if dst.device.type != "cpu" or not dst.is_contiguous():
            raise ValueError("DirectAlignedReader requires a contiguous CPU tensor")
        if dst.nbytes:
            self.read_into_ptr(offset, dst.nbytes, dst.data_ptr())
        return dst


@dataclass
class StreamingStats:
    """Per-step consumer streaming telemetry."""
    vram_heads: int = 0
    pinned_heads: int = 0
    ram_heads: int = 0
    disk_heads: int = 0
    disk_bytes: int = 0
    pinned_bytes: int = 0
    pageable_bytes: int = 0
    wait_seconds: float = 0.0
    o_direct_active: bool = False
    o_direct_fallback: bool = False
    head0_prefetches: int = 0
    moe_kernel: str = ""
    stripe_enabled: bool = False

    def reset_step(self):
        self.disk_bytes = 0
        self.pinned_bytes = 0
        self.pageable_bytes = 0
        self.wait_seconds = 0.0
        self.head0_prefetches = 0


@dataclass
class StripePlan:
    """Per-head 3-tier cache placement plan across all MoE layers.

    Within every MoE layer, head indices are strictly ordered:
      - ``[0 .. n_disk - 1]``: Disk (lowest indices so Head 0 prefetches during Attention!)
      - ``[n_disk .. n_disk + n_pinned - 1]``: Page-locked Pinned Host RAM
      - ``[n_disk + n_pinned .. H - n_vram - 1]``: Pageable Host RAM
      - ``[H - n_vram .. H - 1]``: GPU VRAM (highest indices, zero disk/PCIe traffic!)
    """
    layer_tiers: dict[int, tuple[str, ...]] = field(default_factory=dict)
    num_heads: int = 0
    vram_heads: int = 0
    pinned_heads: int = 0
    ram_heads: int = 0
    disk_heads: int = 0
    vram_reserved_bytes: int = 0
    ram_reserved_bytes: int = 0
    head_bytes: dict[int, int] = field(default_factory=dict)

    def tier_for(self, layer_idx, head_idx):
        tiers = self.layer_tiers.get(layer_idx)
        if tiers is None or not (0 <= head_idx < len(tiers)):
            return None
        return tiers[head_idx]

    def disk_head_count(self, layer_idx):
        tiers = self.layer_tiers.get(layer_idx)
        if not tiers:
            return 0
        return sum(1 for t in tiers if t == "disk")

    def has_disk_heads(self, layer_idx):
        return self.disk_head_count(layer_idx) > 0

    def summary(self):
        total = self.vram_heads + self.pinned_heads + self.ram_heads + self.disk_heads
        return (
            f"{total} MoE heads striped: {self.vram_heads} VRAM, "
            f"{self.pinned_heads} Pinned RAM, {self.ram_heads} Pageable RAM, "
            f"{self.disk_heads} Disk"
        )


def _is_moe_bank_key(key):
    return (
        ".moe_mlp.W_gate_up." in key
        or ".moe_mlp.W_down." in key
        or key.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down"))
    )


def _is_bank_shared_aux_key(key):
    return key.endswith((
        ".comfy_quant", ".weight_codebook", ".weight_lut5", ".weight_lut3",
        ".weight_lut_v1", ".weight_lut_v2",
    ))


def _distribute_counts(total_items, capacities):
    """Distribute up to `total_items` evenly across buckets via Bresenham spread, honoring per-bucket caps."""
    n = len(capacities)
    if n == 0 or total_items <= 0:
        return [0] * n
    cap_sum = sum(capacities)
    target = min(int(total_items), cap_sum)
    counts = [0] * n
    # First pass: Bresenham proportional spread across all buckets.
    assigned = 0
    for i in range(n):
        want = (i + 1) * target // n - i * target // n
        take = min(want, capacities[i])
        counts[i] = take
        assigned += take
    # Second pass: distribute any remainder from capped buckets evenly.
    rem = target - assigned
    while rem > 0:
        progressed = False
        for i in range(n):
            if rem <= 0:
                break
            if counts[i] < capacities[i]:
                counts[i] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return counts


def _checkpoint_tier_bytes(layer_files, moe_layers, num_heads):
    """Inspect safetensors headers only (zero payload I/O) for MoE head and dense sizes."""
    moe_list = [i for i in moe_layers if 0 <= i < len(layer_files)]
    if not moe_list or num_heads <= 1:
        return None
    moe_set = set(moe_list)
    head_bytes = {}
    dense_bytes = 0
    for idx, path in enumerate(layer_files):
        try:
            st = Path(path).stat()
            offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
        except OSError:
            offsets = None
        if not offsets:
            if idx in moe_set:
                return None
            continue
        bank_sum = 0
        for key, (a, b) in offsets.items():
            nb = b - a
            if nb <= 0:
                continue
            if idx in moe_set and _is_moe_bank_key(key) and not _is_bank_shared_aux_key(key):
                bank_sum += nb
            elif nb >= _MIN_CACHE_BYTES:
                dense_bytes += nb
        if idx in moe_set:
            if bank_sum <= 0:
                return None
            head_bytes[idx] = max(1, bank_sum // num_heads)
    total_moe_bytes = sum(head_bytes[i] * num_heads for i in moe_list)
    return moe_list, head_bytes, total_moe_bytes, dense_bytes


def plan_striped_cache(
    layer_files,
    moe_layers,
    num_heads,
    vram_bytes,
    ram_bytes,
    pinned_bytes=0,
    *,
    dense_vram_reserved=0,
    dense_ram_reserve_frac=0.25,
):
    """Build a balanced layer-striped 3-tier cache plan across all MoE layers.

    Inspects safetensors headers only (zero weight payload I/O). Distributes VRAM,
    Pinned RAM, Pageable RAM, and Disk budgets evenly across `moe_layers`, placing
    Disk heads at the lowest head indices (`0, 1, ...`) of every layer so Head 0
    overlaps with Attention on every single layer.
    """
    if num_heads <= 1 or (vram_bytes <= 0 and ram_bytes <= 0):
        return None
    info = _checkpoint_tier_bytes(layer_files, moe_layers, num_heads)
    if info is None:
        return None
    moe_list, head_bytes, total_moe_bytes, dense_bytes = info

    vram_for_moe = max(0, int(vram_bytes) - int(dense_vram_reserved))
    ram_avail = max(0, int(ram_bytes))
    # Reserve a bounded RAM slice for dense / Attention weights so Attention never
    # contends with NVMe during Head-0 Disk prefetch, while keeping >=75% of RAM for MoE heads.
    if vram_for_moe + ram_avail >= total_moe_bytes + dense_bytes:
        dense_ram_reserve = dense_bytes
    else:
        dense_ram_reserve = min(dense_bytes, int(ram_avail * dense_ram_reserve_frac))
    ram_for_moe = max(0, ram_avail - dense_ram_reserve)
    dense_pin_reserve = min(dense_ram_reserve, max(0, int(pinned_bytes))) if dense_ram_reserve > 0 else 0
    pinned_for_moe = max(0, min(max(0, int(pinned_bytes)) - dense_pin_reserve, ram_for_moe))

    # Determine average per-head size (layers can vary in size across Super-Neuron Clusters A/B/C).
    avg_hb = max(1, sum(head_bytes[i] for i in moe_list) // len(moe_list))
    m_layers = len(moe_list)
    total_slots = m_layers * num_heads
    max_vram_heads = min(total_slots, vram_for_moe // avg_hb)
    if vram_for_moe + ram_for_moe >= total_moe_bytes:
        max_total_heads = total_slots
    else:
        max_total_heads = min(total_slots, (vram_for_moe + ram_for_moe) // avg_hb)

    def _trim_balanced(counts, budget, *, tie_totals=None):
        """Trim counts to fit within `budget` while preserving balanced per-layer spread."""
        while sum(counts[k] * head_bytes[moe_list[k]] for k in range(m_layers)) > budget:
            best_k = -1
            best_key = None
            for k in range(m_layers):
                if counts[k] <= 0:
                    continue
                hb_k = head_bytes[moe_list[k]]
                key = (
                    (tie_totals[k] if tie_totals is not None else counts[k]),
                    counts[k],
                    hb_k,
                    k,
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_k = k
            if best_k < 0:
                break
            counts[best_k] -= 1
            if tie_totals is not None:
                tie_totals[best_k] -= 1

    # Distribute total cached heads (VRAM + RAM) evenly FIRST so Disk head counts
    # across all MoE layers NEVER differ by more than 1 (no constructive wave interference!).
    total_cached = _distribute_counts(max_total_heads, [num_heads] * m_layers)
    vram_counts = _distribute_counts(max_vram_heads, total_cached)
    _trim_balanced(vram_counts, vram_for_moe)

    ram_counts = [total_cached[k] - vram_counts[k] for k in range(m_layers)]
    _trim_balanced(ram_counts, ram_for_moe, tie_totals=[vram_counts[k] + ram_counts[k] for k in range(m_layers)])

    max_pinned_heads = min(sum(ram_counts), pinned_for_moe // avg_hb)
    pinned_counts = _distribute_counts(max_pinned_heads, ram_counts)
    _trim_balanced(pinned_counts, pinned_for_moe)

    layer_tiers = {}
    tot_v = tot_p = tot_r = tot_d = 0
    vram_res = ram_res = 0
    for k, layer_idx in enumerate(moe_list):
        nv = vram_counts[k]
        nr_tot = ram_counts[k]
        np_ = pinned_counts[k]
        npg = nr_tot - np_
        nd = num_heads - nv - nr_tot
        # Strict head-index order: Disk first (0..nd-1), then Pinned RAM, Pageable RAM, VRAM last.
        tiers = ("disk",) * nd + ("pinned",) * np_ + ("ram",) * npg + ("vram",) * nv
        layer_tiers[layer_idx] = tiers
        tot_v += nv
        tot_p += np_
        tot_r += npg
        tot_d += nd
        hb = head_bytes[layer_idx]
        vram_res += nv * hb
        ram_res += nr_tot * hb

    return StripePlan(
        layer_tiers=layer_tiers,
        num_heads=num_heads,
        vram_heads=tot_v,
        pinned_heads=tot_p,
        ram_heads=tot_r,
        disk_heads=tot_d,
        vram_reserved_bytes=vram_res,
        ram_reserved_bytes=ram_res,
        head_bytes=head_bytes,
    )


def uncached_file_ranges_for_layer(path, layer_idx, cached_keys=None, stripe_plan=None, *,
                                   min_gap=None, min_bytes=None):
    """Like `uncached_file_ranges`, but only includes Disk-resident head slices for striped layers."""
    if stripe_plan is None or layer_idx not in stripe_plan.layer_tiers:
        return uncached_file_ranges(path, cached_keys, min_gap=min_gap, min_bytes=min_bytes)
    if min_gap is None:
        min_gap = _WARM_CHUNK_BYTES
    if min_bytes is None:
        min_bytes = _MIN_WARM_BYTES
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size < min_bytes:
        return []
    offsets = _tensor_ranges(path, size)
    if offsets is None:
        return [(0, size)]
    tiers = stripe_plan.layer_tiers[layer_idx]
    num_heads = len(tiers)
    cached_set = cached_keys or ()
    spans = []
    for name, (a, b) in offsets.items():
        if _is_moe_bank_key(name) and not _is_bank_shared_aux_key(name) and num_heads > 0:
            total = b - a
            for h, tier in enumerate(tiers):
                if tier == "disk":
                    lo = a + (total * h) // num_heads
                    hi = a + (total * (h + 1)) // num_heads
                    if hi > lo:
                        spans.append((lo, hi))
        elif name not in cached_set:
            spans.append((a, b))
    if sum(b - a for a, b in spans) < min_bytes:
        return []
    return _merge_ranges(spans, min_gap)


def readahead_workers(device, cache):
    """Choose sequential read streams from effective CPU cores and available memory."""
    cores = _effective_cpu_count()
    if cores < 4:
        return 1
    ram, vram = cache.used_gib() if cache else (0, 0)
    total_ram = _readahead_capacity() / _GIB + ram
    # Leave CPU budget for BankReader's staging workers and the main thread so
    # concurrent warming and staging do not trigger cgroup CFS throttling.
    cpu_cap = max(2, cores - _staging_copy_workers() - 1)
    if cores >= 16 and _cuda_headroom(device) / _GIB + vram >= 48 and total_ram >= 128:
        target = 8
    elif cores >= 8 and total_ram >= 40:
        target = 6
    elif cores >= 4 and total_ram >= 20:
        target = 4
    else:
        target = 2
    return min(target, cpu_cap)


def _host_headroom():
    # Leave space for the OS, file cache, transient pinned batches and other apps.
    return max(0, _available_ram() - 8 * _GIB)


def _canonical_device(device):
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return target


def _unified_memory(device):
    """True where the GPU allocates from system RAM (DGX Spark)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return index < torch.cuda.device_count() and bool(
        getattr(torch.cuda.get_device_properties(index), "is_integrated", False))


def to_device(tensor, device, **kwargs):
    """Copy to `device`, on DGX Spark by way of ordinary memory.

    There CUDA reads a safetensors memory map at 0.16 GB/s, page cache hot or
    not, and an anonymous copy of the same tensor at 6 GB/s or more.
    """
    if tensor.device.type == "cpu" and _unified_memory(device):
        tensor = tensor.clone()
    return tensor.to(device, **kwargs)


def _cuda_headroom(device):
    """Usable free CUDA bytes respecting any active per-process allocator cap."""
    device = torch.device(device)
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    if _unified_memory(device):
        # CUDA reports MemFree here, so the page cache our own streaming fills
        # looks used. The kernel gives it back to a CUDA allocation.
        free = max(free, _available_ram())
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(device)
    headroom = min(free + torch.cuda.memory_reserved(device), total * fraction)
    return int(max(0, headroom - torch.cuda.memory_allocated(device)))


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: float = 0
    vram_cache_gb: float = 0

    def __post_init__(self):
        if min(self.ram_cache_gb, self.vram_cache_gb) < 0:
            raise ValueError("Cache sizes cannot be negative")
        if not 1 <= self.experts_per_batch <= 128 or self.token_chunk < 1:
            raise ValueError("Invalid expert batch or token chunk size")


def inspect_checkpoint(root, layers=40):
    """Validate all file references up front without reading tensor payloads."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {index}. Download a complete MAGI-2 model folder.")
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = []
    for i in range(-1, layers):
        prefix = "block.layers.%d." % i
        names = {path for k, path in keys.items() if k.startswith(
            ("pre_adapter.", "post_adapter.") if i == -1 else prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected one shard for {'adapters' if i < 0 else prefix}, found {len(names)}")
        name, = names
        if not name.endswith(".safetensors") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid MAGI-2 shard filename {name}")
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 download, missing {file}")
        # A partial download should fail before Qwen or a denoising pass runs.
        with safe_open(file, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in keys.items() if v == name}:
                raise ValueError(f"Shard and index disagree for {name}")
        files.append(file)
    return files


@lru_cache(maxsize=8)
def _hadamard(device, dtype):
    h = 1 - 2 * torch.eye(4, device="cpu").flip(1)
    h = torch.kron(h, h)
    return (torch.kron(h, h) / 16).to(device=device, dtype=dtype)


def rotate(x):
    """ConvRot is orthogonal. Rotate the much smaller input instead of the weights."""
    return torch.mm(x.reshape(-1, 256), _hadamard(x.device, x.dtype)).view_as(x)


@lru_cache(maxsize=8)
def _levels(device):
    mag = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(mag + tuple(-v for v in mag), device=device, dtype=torch.float32)


AUX = {
    "int8_tensorwise": ("weight_scale",),
    "convrot_w4a4": ("weight_scale",),
    "asym_w4a8_int8": ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    "swiglu_53_convrot": ("weight_scale", "weight_lut5", "weight_lut3"),
    "lm5_bp_convrot": ("weight_hi", "weight_scale", "weight_lut5"),
    "sn_qtip_l12": ("weight_scale", "weight_lut_v1", "weight_lut_v2"),
    "nvfp4": ("weight_scale", "weight_scale_2"),
    "bf16": (),
}


def is_shared_part(fmt, part_idx, is_bank=True):
    """Return True if tensor part `part_idx` is shared across all experts/rows (never sliced on dim 0)."""
    if fmt == "asym_w4a8_int8" and part_idx == 3:
        return True
    if fmt == "swiglu_53_convrot" and part_idx in (2, 3):
        return True
    if fmt == "lm5_bp_convrot" and part_idx == 3:
        return True
    if fmt == "sn_qtip_l12" and part_idx in (2, 3):
        return True
    if fmt == "nvfp4" and part_idx == 2 and not is_bank:
        return True
    return False


def unpack(fmt, data, spec=None):
    """Return dense BF16 in the stored basis. Expert dimensions are preserved."""
    q, *aux = data
    if fmt == "bf16":
        return q
    if fmt == "sn_qtip_l12":
        if spec is None:
            raise ValueError("sn_qtip_l12 unpack requires .comfy_quant spec metadata")
        from .sn_qtip import dequant_sn_qtip_down_bf16, dequant_sn_qtip_gate_up_bf16
        role = spec.get("role")
        if role == "gate_up":
            return dequant_sn_qtip_gate_up_bf16(data, spec)
        if role == "down":
            return dequant_sn_qtip_down_bf16(data, spec)
        raise ValueError(f"Unknown sn_qtip_l12 role {role!r}")
    fused = fast_unpack(fmt, data)
    if fused is not None:
        return fused
    if fmt == "int8_tensorwise":
        return (q.float() * aux[0]).bfloat16()
    if fmt == "convrot_w4a4":
        v = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
        return v.float().mul_(aux[0].unsqueeze(-1)).bfloat16()
    if fmt == "nvfp4":
        tiles, scale = aux
        rows, cols = tiles.shape[-2:]
        s = tiles.view(torch.uint8).reshape(-1, rows // 128, cols // 4, 32, 4, 4)
        s = s.permute(0, 1, 4, 3, 2, 5).reshape(-1, rows, cols).view(torch.float8_e4m3fn)
        s = s.float().mul_(scale.reshape(-1, 1, 1))
        codes = torch.stack((q >> 4, q & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), _levels(q.device)[:, None])
        return v.view(*s.shape, 16).mul_(s[..., None]).reshape(*q.shape[:-1], -1).bfloat16()
    if fmt == "asym_w4a8_int8":
        relative, channel, lut = aux
        codes = torch.stack((q & 15, (q >> 4) & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), lut[:, None]).view(*relative.shape, 16)
        v.mul_(relative.float()[..., None]).round_().clamp_(-127, 127)
        return v.flatten(-2).mul_(channel[..., None]).bfloat16()
    if fmt == "swiglu_53_convrot":
        scales, lut5, lut3 = aux
        g_i8 = lut5[(q & 31).long()]
        u_i8 = lut3[(q >> 5).long()]
        w_i8 = torch.cat((g_i8, u_i8), dim=-2)
        return w_i8.float().mul_(scales.unsqueeze(-1)).bfloat16()
    if fmt == "lm5_bp_convrot":
        hi, scales, lut5 = aux
        lo_n = torch.stack((q & 15, (q >> 4) & 15), dim=-1).flatten(-2)
        hi_b = torch.stack([(hi >> b) & 1 for b in range(8)], dim=-1).flatten(-2)
        w_i8 = lut5[(lo_n | (hi_b << 4)).long()]
        return w_i8.float().mul_(scales.unsqueeze(-1)).bfloat16()
    raise ValueError(f"Unsupported MAGI-2 format {fmt}")


class HostCache:
    """Hold packed tensors across steps in optional VRAM and page-locked host memory budgets.

    Supports both whole-tensor caching and per-head layer-striped 3-tier placement
    (VRAM / Pinned Host RAM / Pageable Host RAM / Disk). Uses a fixed set of
    weights, as rotating LRU caches have no hits with repeated sequential passes
    over a model larger than host RAM.
    """
    def __init__(self, budget_gb, vram_gb=0, device="cpu", *, pinned_gb=None):
        self.remaining = int(budget_gb * _GIB)
        self.device = torch.device(device)
        self.vram_remaining = 0
        if vram_gb and self.device.type == "cuda":
            headroom = _cuda_headroom(self.device) - 8 * _GIB
            self.vram_remaining = int(max(0, min(vram_gb * _GIB, headroom)))
        self.pinned_remaining = 0
        self._pinned_explicit = False
        if (
            self.remaining > 0
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and not _unified_memory(self.device)
            and _pinned_cache_enabled()
        ):
            env_pin = os.environ.get("MAGI2_PINNED_CACHE_GB", "").strip()
            if pinned_gb is not None:
                cap = int(max(0.0, float(pinned_gb)) * _GIB)
                self._pinned_explicit = True
            elif env_pin:
                try:
                    cap = int(max(0.0, float(env_pin)) * _GIB)
                    self._pinned_explicit = True
                except ValueError:
                    cap = _auto_pinned_cap(self.remaining)
            else:
                cap = _auto_pinned_cap(self.remaining)
            self.pinned_remaining = max(0, min(self.remaining, cap))
        self.tensors = {}
        self.head_tensors = {}
        self.stripe_plan = None
        self._stripe_vram_reserved = 0
        self._stripe_ram_reserved = 0
        self._pin_warned = False
        self._pin_spilled_logged = False
        self.frozen = False
        self.ram_used = self.vram_used = self.pinned_used = 0
        self.dense_reserved = 0

    def recalibrate_pinned_for_model(self, total_model_bytes):
        """Refine automatic pinned quota once the checkpoint's exact size is known.

        When the checkpoint fits comfortably inside VRAM + RAM (e.g. 144.8 GiB
        LDLQ-258 on a 200 GB RAM + 32 GB VRAM PC), host usage is smaller than
        `self.remaining`, allowing more pinned heads while strictly bounding
        power-of-2 physical shmem overhead within free RAM headroom.
        """
        if (
            self._pinned_explicit
            or self.frozen
            or self.ram_used > 0
            or self.remaining <= 0
            or self.device.type != "cuda"
            or not torch.cuda.is_available()
            or _unified_memory(self.device)
            or not _pinned_cache_enabled()
        ):
            return
        total = max(0, int(total_model_bytes))
        host_needed = max(0, total - min(self.vram_remaining, total))
        self.pinned_remaining = _auto_pinned_cap(self.remaining, target_host_bytes=host_needed)

    def set_stripe_plan(self, plan):
        """Install a layer-striped per-head placement plan and reserve its budgets."""
        self.stripe_plan = plan
        if plan is None:
            self._stripe_vram_reserved = 0
            self._stripe_ram_reserved = 0
        else:
            self._stripe_vram_reserved = plan.vram_reserved_bytes
            self._stripe_ram_reserved = plan.ram_reserved_bytes

    def has_entries(self):
        return bool(self.tensors or self.head_tensors)

    def clear(self):
        self.tensors.clear()
        self.head_tensors.clear()
        self.ram_used = self.vram_used = self.pinned_used = 0
        self.stripe_plan = None
        self._stripe_vram_reserved = 0
        self._stripe_ram_reserved = 0

    def reserve_dense(self, files):
        """Keep VRAM for every layer's dense weights ahead of the expert banks.

        A bank streams once per step with direct reads. The dense weights, 3% of
        the model, are read again for every token chunk.
        """
        self.dense_reserved = 0
        for path in files:
            st = Path(path).stat()
            for key, (a, b) in (_tensor_offsets(str(path), st.st_size, st.st_mtime_ns) or {}).items():
                if key not in self.tensors and _MIN_CACHE_BYTES <= b - a < _BANK_BYTES:
                    self.dense_reserved += b - a

    def limits_gib(self):
        """Effective startup budgets. Host headroom is also checked on every insertion."""
        ram = min(self.remaining, _host_headroom()) if self.remaining else 0
        return ram / _GIB, self.vram_remaining / _GIB

    def used_gib(self):
        # A safety stop can zero a remaining budget without using it.
        return self.ram_used / _GIB, self.vram_used / _GIB

    def tier_gib(self):
        """Return (vram_gib, pinned_ram_gib, pageable_ram_gib)."""
        pageable = max(0, self.ram_used - self.pinned_used)
        return self.vram_used / _GIB, self.pinned_used / _GIB, pageable / _GIB

    def _alloc_host_buffer(self, shape, dtype, nbytes, *, prefer_pinned=True,
                           headroom=None, reserve_after=0):
        """Allocate a host buffer, preferring page-locked pinned RAM within quota.

        Checks live host headroom against PyTorch CachingHostAllocator's exact
        power-of-2 physical allocation size plus `reserve_after` so pinned bloat
        cleanly spills into pageable RAM instead of freezing the cache or OOMing.
        """
        if prefer_pinned and nbytes <= self.pinned_remaining and self.device.type == "cuda":
            pin_phys = _pinned_alloc_bytes(nbytes)
            need_phys = pin_phys if self._pinned_explicit else (pin_phys + max(0, int(reserve_after)))
            if headroom is not None and headroom < need_phys:
                self.pinned_remaining = 0
                if not self._pin_spilled_logged:
                    self._pin_spilled_logged = True
                    logging.getLogger(__name__).info(
                        "MAGI-2 spilling remaining host cache to pageable RAM at %.2f GiB pinned "
                        "to preserve free RAM (%.2f GiB host headroom left)",
                        self.pinned_used / _GIB, headroom / _GIB,
                    )
                return torch.empty(shape, dtype=dtype, device="cpu"), False
            try:
                return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True), True
            except (RuntimeError, MemoryError) as exc:
                self.pinned_remaining = 0
                if not self._pin_warned:
                    self._pin_warned = True
                    logging.getLogger(__name__).warning(
                        "MAGI-2 pinned host cache limit reached at %.2f GiB, falling back to pageable RAM: %s",
                        self.pinned_used / _GIB, exc,
                    )
        return torch.empty(shape, dtype=dtype, device="cpu"), False

    def _copy_host_tensor(self, src, dst):
        if (
            isinstance(src, torch.Tensor)
            and src.device.type == "cpu"
            and src.is_contiguous()
            and dst.is_contiguous()
            and _LIBC_MEMCPY is not None
            and src.nbytes >= _PARALLEL_COPY_MIN_BYTES
        ):
            nw = _staging_copy_workers()
            nb = src.nbytes
            if nw > 1:
                ch = ((nb + nw - 1) // nw + 4095) & ~4095
                src_ptr, dst_ptr = src.data_ptr(), dst.data_ptr()
                with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="magi-cache") as pool:
                    futs = []
                    o = 0
                    while o < nb:
                        sz = min(ch, nb - o)
                        futs.append(pool.submit(_LIBC_MEMCPY, dst_ptr + o, src_ptr + o, sz))
                        o += sz
                    for fut in futs:
                        fut.result()
            else:
                _LIBC_MEMCPY(dst.data_ptr(), src.data_ptr(), nb)
        else:
            dst.copy_(src)

    def get(self, handle, key):
        if key in self.tensors:
            return self.tensors[key]
        value = handle.get_tensor(key)
        if self.frozen or value.nbytes < _MIN_CACHE_BYTES:
            return value
        bank = value.nbytes >= _BANK_BYTES
        vram_guard = (self.dense_reserved if bank else 0) + self._stripe_vram_reserved
        if value.nbytes <= self.vram_remaining - vram_guard:
            try:
                self.tensors[key] = to_device(value, self.device)
                if not bank:
                    self.dense_reserved = max(0, self.dense_reserved - value.nbytes)
                self.vram_remaining -= value.nbytes
                self.vram_used += value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.vram_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        ram_avail = self.remaining - self._stripe_ram_reserved
        if value.nbytes > ram_avail:
            return value
        headroom = _host_headroom()
        if headroom < value.nbytes:
            logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
            # A later, smaller tensor can still fit in the GPU cache.
            self.remaining = 0
            self.pinned_remaining = 0
            self._stripe_ram_reserved = 0
            self.frozen = self.vram_remaining < _MIN_CACHE_BYTES
            return value
        if isinstance(value, torch.Tensor) and value.device.type == "cpu":
            reserve_after = (
                self._stripe_ram_reserved if self.stripe_plan is not None
                else max(0, self.remaining - value.nbytes)
            )
            dst, is_pinned = self._alloc_host_buffer(
                value.shape, value.dtype, value.nbytes, prefer_pinned=True,
                headroom=headroom, reserve_after=reserve_after,
            )
            self._copy_host_tensor(value, dst)
            self.tensors[key] = dst
            if is_pinned:
                self.pinned_remaining = max(0, self.pinned_remaining - value.nbytes)
                self.pinned_used += value.nbytes
        else:
            self.tensors[key] = value.clone()
        self.remaining -= value.nbytes
        self.ram_used += value.nbytes
        return self.tensors[key]

    def get_head(self, raw_tensor, key, head_idx, expert_slice, tier, *,
                 source_path=None, file_offset=None, reader=None):
        """Cache a single MoE head slice `[lo:hi]` into its assigned tier ('vram', 'pinned', 'ram', 'disk').

        Returns `(tensor, actual_tier)` where `actual_tier` is `'disk'` if not cached.
        """
        ckey = (key, head_idx)
        cached = self.head_tensors.get(ckey)
        if cached is not None:
            if cached.is_cuda:
                return cached, "vram"
            return cached, ("pinned" if cached.is_pinned() else "ram")
        lo, hi = expert_slice
        view = raw_tensor[lo:hi]
        nb = view.nbytes
        if self.frozen or tier == "disk" or nb <= 0:
            return view, "disk"

        if tier == "vram":
            self._stripe_vram_reserved = max(0, self._stripe_vram_reserved - nb)
            if nb <= self.vram_remaining:
                try:
                    # Read directly via reader into a temporary host buffer on unified memory,
                    # or transfer the slice cleanly onto GPU.
                    gpu_t = to_device(view.contiguous(), self.device)
                    self.head_tensors[ckey] = gpu_t
                    self.vram_remaining -= nb
                    self.vram_used += nb
                    return gpu_t, "vram"
                except torch.cuda.OutOfMemoryError:
                    self.vram_remaining = 0
                    self._stripe_vram_reserved = 0
                    logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth during head striping")
            # Fall back to host cache if VRAM couldn't take this head.
            tier = "pinned" if self.pinned_remaining >= nb else "ram"

        if tier in ("pinned", "ram"):
            self._stripe_ram_reserved = max(0, self._stripe_ram_reserved - nb)
            if nb > self.remaining:
                return view, "disk"
            headroom = _host_headroom()
            if headroom < nb:
                logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
                self.remaining = 0
                self.pinned_remaining = 0
                self._stripe_ram_reserved = 0
                return view, "disk"
            dst, is_pinned = self._alloc_host_buffer(
                view.shape, view.dtype, nb, prefer_pinned=(tier == "pinned"),
                headroom=headroom, reserve_after=self._stripe_ram_reserved,
            )
            loaded_direct = False
            if reader is not None and file_offset is not None:
                abs_off, spec_nb = file_offset
                if spec_nb == nb:
                    try:
                        reader.read_into_tensor(abs_off, dst)
                        loaded_direct = True
                    except OSError:
                        loaded_direct = False
            elif source_path is not None and file_offset is not None and _LIBC_PREAD is not None:
                abs_off, spec_nb = file_offset
                if spec_nb == nb:
                    try:
                        with DirectAlignedReader(source_path) as dr:
                            dr.read_into_tensor(abs_off, dst)
                        loaded_direct = True
                    except OSError:
                        loaded_direct = False
            if not loaded_direct:
                self._copy_host_tensor(view.contiguous(), dst)
            self.head_tensors[ckey] = dst
            self.remaining -= nb
            self.ram_used += nb
            if is_pinned:
                self.pinned_remaining = max(0, self.pinned_remaining - nb)
                self.pinned_used += nb
            return dst, ("pinned" if is_pinned else "ram")
        return view, "disk"


@lru_cache(maxsize=64)
def _tensor_offsets(path_str, size, mtime_ns):
    """Cached safetensors key -> (abs_start, abs_end) map for direct pread staging."""
    try:
        with open(path_str, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            header_len, = struct.unpack("<Q", raw_len)
            if header_len > min(size - 8, 100_000_000):
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    base = 8 + header_len
    out = {}
    for k, info in header.items():
        if k == "__metadata__" or not isinstance(info, dict):
            continue
        offs = info.get("data_offsets")
        if offs and len(offs) == 2:
            a, b = base + int(offs[0]), base + int(offs[1])
            if 0 <= a <= b <= size:
                out[k] = (a, b)
    return out


class Matrix:
    """Readers refer to a live CPU memory map or tiered per-head cache. Slices select rows or whole experts."""
    def __init__(self, handle, key, shape, cache=None, *, source=None, num_heads=1, layer_idx=None):
        self.shape = tuple(shape)
        self.bank = len(shape) == 3
        self.num_heads = int(num_heads) if (self.bank and num_heads > 1) else 1
        self._experts_per_head = (self.shape[0] // self.num_heads) if self.bank else self.shape[0]
        self._head_parts = None
        self._head_tiers = None
        self._head_file_parts = None
        prefix = key if self.bank else key.removesuffix(".weight")
        meta = prefix + ".comfy_quant"
        self.spec = None
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.spec = cfg
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]

        path = Path(source) if source is not None else None
        offsets = None
        if path is not None and self.bank and (_LIBC_PREAD is not None or _WIN_READ_ENABLED):
            try:
                st = path.stat()
                offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
            except OSError:
                offsets = None

        planned_tiers = None
        if (
            self.bank
            and self.num_heads > 1
            and self.shape[0] % self.num_heads == 0
            and cache is not None
            and cache.stripe_plan is not None
            and layer_idx is not None
            and layer_idx in cache.stripe_plan.layer_tiers
            and len(cache.stripe_plan.layer_tiers[layer_idx]) == self.num_heads
        ):
            planned_tiers = cache.stripe_plan.layer_tiers[layer_idx]

        if planned_tiers is not None:
            # Per-head 3-tier striped placement: load each head slice into its assigned tier
            # without ever copying or materializing the full bank in RAM!
            raw_parts = [handle.get_tensor(name) for name in names]
            self.parts = raw_parts
            self._validate_primary_shape(key)
            self._init_striped_heads(raw_parts, names, planned_tiers, cache, path, offsets)
        else:
            self.parts = [cache.get(handle, name) if cache else handle.get_tensor(name) for name in names]
            self._validate_primary_shape(key)
            # Match tiny auxiliary tensors (LUTs, scales) to primary weight's tier so pinned/VRAM
            # heads never stall on pageable 32B LUTs.
            if len(self.parts) > 1 and isinstance(self.parts[0], torch.Tensor):
                p0 = self.parts[0]
                if p0.is_cuda:
                    self.parts = [
                        t if (not isinstance(t, torch.Tensor) or t.is_cuda) else to_device(t, p0.device)
                        for t in self.parts
                    ]
                elif p0.device.type == "cpu" and p0.is_pinned():
                    new_parts = []
                    for t in self.parts:
                        if isinstance(t, torch.Tensor) and t.device.type == "cpu" and not t.is_pinned() and t.nbytes <= 65536:
                            try:
                                t = t.pin_memory()
                            except (RuntimeError, MemoryError):
                                pass
                        new_parts.append(t)
                    self.parts = new_parts

        self.rotated = self.fmt in (
            "convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8",
            "swiglu_53_convrot", "lm5_bp_convrot", "sn_qtip_l12",
        )
        self._file_parts = None
        if self._head_file_parts is not None:
            # Expose file path specs of disk heads so BankReader opens the shard descriptor.
            disk_specs = None
            for h_specs in self._head_file_parts:
                if h_specs is not None:
                    disk_specs = h_specs
                    break
            self._file_parts = disk_specs
        elif path is not None and self.bank and offsets:
            cached = cache.tensors if cache is not None else ()
            specs = []
            any_file = False
            for i, (name, t) in enumerate(zip(names, self.parts)):
                shared = is_shared_part(self.fmt, i, self.bank)
                if (name not in cached and isinstance(t, torch.Tensor)
                        and t.device.type == "cpu" and not t.is_pinned()
                        and t.is_contiguous() and t.nbytes
                        and name in offsets):
                    a, b = offsets[name]
                    if b - a == t.nbytes and (shared or (t.shape[0] > 0 and t.nbytes % t.shape[0] == 0)):
                        row_bytes = 0 if shared else t.nbytes // t.shape[0]
                        specs.append((str(path), a, row_bytes, shared))
                        any_file = True
                        continue
                specs.append(None)
            if any_file:
                self._file_parts = tuple(specs)

    def _validate_primary_shape(self, key):
        if self.fmt == "sn_qtip_l12":
            if not self.spec or "bytes_per_expert" not in self.spec:
                raise ValueError(f"Missing bytes_per_expert in sn_qtip_l12 metadata for {key}")
            expected = (self.shape[0], int(self.spec["bytes_per_expert"]))
        elif self.fmt == "swiglu_53_convrot":
            expected = (*self.shape[:-2], self.shape[-2] // 2, self.shape[-1])
        else:
            packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8", "lm5_bp_convrot")
            expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}")

    def _init_striped_heads(self, raw_parts, names, planned_tiers, cache, path, offsets):
        """Populate per-head tiered parts and exact per-head file offset specs."""
        ep = self._experts_per_head
        total_e = self.shape[0]
        # Reuse a single DirectAlignedReader across all RAM/Pinned heads in this bank on step 1.
        need_disk_fill = (
            not cache.frozen
            and path is not None
            and offsets is not None
            and any(t in ("pinned", "ram") for t in planned_tiers)
        )
        reader = DirectAlignedReader(path) if need_disk_fill else None
        shared_gpu = {}
        shared_pin = {}
        head_parts = []
        head_tiers = []
        head_file_parts = []
        try:
            for h, target_tier in enumerate(planned_tiers):
                lo, hi = h * ep, (h + 1) * ep
                parts_h = []
                specs_h = []
                any_file_h = False
                actual_tier = target_tier
                for i, (name, raw) in enumerate(zip(names, raw_parts)):
                    shared = is_shared_part(self.fmt, i, self.bank)
                    if shared:
                        if actual_tier == "vram":
                            t_sh = shared_gpu.get(i)
                            if t_sh is None:
                                t_sh = to_device(raw, cache.device)
                                shared_gpu[i] = t_sh
                            parts_h.append(t_sh)
                            specs_h.append(None)
                        elif actual_tier == "pinned":
                            t_sh = shared_pin.get(i)
                            if t_sh is None:
                                try:
                                    t_sh = raw.pin_memory() if raw.device.type == "cpu" and not raw.is_pinned() else raw
                                except (RuntimeError, MemoryError):
                                    t_sh = raw
                                shared_pin[i] = t_sh
                            parts_h.append(t_sh)
                            specs_h.append(None)
                        else:
                            parts_h.append(raw)
                            if offsets and name in offsets and path is not None:
                                a, b = offsets[name]
                                if b - a == raw.nbytes:
                                    specs_h.append((str(path), a, 0, True))
                                    any_file_h = True
                                else:
                                    specs_h.append(None)
                            else:
                                specs_h.append(None)
                        continue

                    file_off = None
                    row_bytes = 0
                    base_a = 0
                    if offsets and name in offsets and path is not None and total_e > 0:
                        a, b = offsets[name]
                        if b - a == raw.nbytes and raw.nbytes % total_e == 0:
                            row_bytes = raw.nbytes // total_e
                            base_a = a
                            file_off = (a + lo * row_bytes, (hi - lo) * row_bytes)

                    tier_req = actual_tier if i > 0 else target_tier
                    t_h, got_tier = cache.get_head(
                        raw, name, h, (lo, hi), tier_req,
                        source_path=path, file_offset=file_off, reader=reader,
                    )
                    if i == 0:
                        actual_tier = got_tier
                    elif got_tier == "disk" and actual_tier == "vram":
                        # Tiny scale/aux part for a VRAM head: keep on GPU so no H2D stall!
                        t_h = to_device(t_h.contiguous(), cache.device)
                    elif got_tier == "disk" and actual_tier == "pinned" and t_h.nbytes <= 65536:
                        try:
                            t_h = t_h.contiguous().pin_memory()
                        except (RuntimeError, MemoryError):
                            pass
                    parts_h.append(t_h)
                    if got_tier == "disk" and file_off is not None and t_h.device.type == "cpu" and not t_h.is_pinned():
                        specs_h.append((str(path), base_a, row_bytes, False))
                        any_file_h = True
                    else:
                        specs_h.append(None)

                head_parts.append(parts_h)
                head_tiers.append(actual_tier)
                head_file_parts.append(tuple(specs_h) if any_file_h else None)
        finally:
            if reader is not None:
                reader.close()

        self._head_parts = head_parts
        self._head_tiers = tuple(head_tiers)
        self._head_file_parts = head_file_parts

    def head_tier(self, head_idx):
        """Return the active storage tier ('disk', 'ram', 'pinned', 'vram') for `head_idx`."""
        if self._head_tiers is not None and 0 <= head_idx < len(self._head_tiers):
            return self._head_tiers[head_idx]
        p0 = self.parts[0]
        if isinstance(p0, torch.Tensor):
            if p0.is_cuda:
                return "vram"
            if p0.device.type == "cpu" and p0.is_pinned():
                return "pinned"
        return "disk" if self._file_parts is not None else "ram"

    def all_on_device(self, device):
        dev = torch.device(device)
        if self._head_parts is not None:
            return all(t.device == dev for hp in self._head_parts for t in hp)
        return all(t.device == dev for t in self.parts)

    def read_file_specs(self, begin, end):
        """Return per-part (path_str, abs_offset, nbytes) for uncached file-backed slices, or None."""
        if self._head_file_parts is not None:
            ep = self._experts_per_head
            h = begin // ep
            if 0 <= h < len(self._head_file_parts) and end <= (h + 1) * ep:
                h_specs = self._head_file_parts[h]
                if h_specs is None:
                    return None
                out = []
                for spec, t in zip(h_specs, self._head_parts[h]):
                    if spec is None:
                        out.append(None)
                    else:
                        path_str, base_off, row_bytes, shared = spec
                        if shared:
                            out.append((path_str, base_off, t.nbytes))
                        else:
                            out.append((path_str, base_off + begin * row_bytes, (end - begin) * row_bytes))
                return out
            return None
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

    def read(self, begin, end, pin=False):
        if self._head_parts is not None:
            ep = self._experts_per_head
            h = begin // ep
            if 0 <= h < len(self._head_parts) and end <= (h + 1) * ep:
                lo_h, hi_h = begin - h * ep, end - h * ep
                result = []
                for i, t in enumerate(self._head_parts[h]):
                    shared = is_shared_part(self.fmt, i, self.bank)
                    part = t if shared else t[lo_h:hi_h]
                    if pin and part.device.type == "cpu" and not part.is_pinned():
                        part = part.pin_memory()
                    result.append(part)
                return result
            # Rare multi-head slice: assemble across touched heads cleanly.
            chunks = [[] for _ in self.parts]
            cur = begin
            while cur < end:
                hh = cur // ep
                stop = min(end, (hh + 1) * ep)
                for i, part in enumerate(self.read(cur, stop, pin=False)):
                    if not is_shared_part(self.fmt, i, self.bank):
                        chunks[i].append(part.cpu())
                    elif not chunks[i]:
                        chunks[i].append(part)
                cur = stop
            result = []
            for i, parts_i in enumerate(chunks):
                merged = parts_i[0] if is_shared_part(self.fmt, i, self.bank) else torch.cat(parts_i, dim=0)
                if pin and merged.device.type == "cpu" and not merged.is_pinned():
                    merged = merged.pin_memory()
                result.append(merged)
            return result
        result = []
        for i, t in enumerate(self.parts):
            shared = is_shared_part(self.fmt, i, self.bank)
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin and part.device.type == "cpu" and not part.is_pinned() else part)
        return result

    def materialize(self, start, end, device):
        # Bound peak scratch for the large dense GLUs. All projection widths
        # and modality boundaries in MAGI-2 align with the NVFP4 scale tiles.
        k = self.shape[-1]
        rows = max(128, (16 * 1024**2 // k // 128) * 128)
        if end - start <= rows:
            data = [to_device(v, device) for v in self.read(start, end)]
            return unpack(self.fmt, data, spec=self.spec)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [to_device(v, device) for v in self.read(pos, stop)]
            out[pos-start:stop-start].copy_(unpack(self.fmt, data, spec=self.spec))
        return out

    def apply(self, x, start, end):
        w = self.materialize(start, end, x.device)
        return torch.nn.functional.linear(rotate(x) if self.rotated else x, w)


@lru_cache(maxsize=8)
def _copy_stream(device):
    # Reuse the same CUDA allocator pool for all heads, layers and steps.
    return torch.cuda.Stream(device=device)


def evict_file(path):
    """Best-effort hint to drop a consumed shard from the OS page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        with open(path, "rb") as f:
            fadvise(f.fileno(), 0, 0, dontneed)
    except OSError:
        pass


def evict_ranges(path, ranges):
    """Best-effort hint to drop specific consumed byte intervals from the OS page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None or not ranges:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            for a, b in ranges:
                if b > a:
                    fadvise(fd, a, b - a, dontneed)
        finally:
            os.close(fd)
    except OSError:
        pass


def _tensor_ranges(path, size):
    """Absolute safetensors payload offsets for optional page-cache hints."""
    try:
        with open(path, "rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            if length > min(size - 8, 100_000_000):
                return None
            header = json.loads(f.read(length).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    base = 8 + length
    spans = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2 and
                all(isinstance(n, int) for n in offsets) and 0 <= offsets[0] <= offsets[1] <= size - base):
            return None
        if offsets[0] != offsets[1]:
            spans[key] = (base + offsets[0], base + offsets[1])
    return spans


def uncached_file_ranges(path, cached_keys=None, *, min_gap=None, min_bytes=None):
    """Return merged [start, end) byte intervals of tensors in path not present in cached_keys."""
    if min_gap is None:
        min_gap = _WARM_CHUNK_BYTES
    if min_bytes is None:
        min_bytes = _MIN_WARM_BYTES
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size < min_bytes:
        return []
    if not cached_keys:
        return [(0, size)]
    offsets = _tensor_ranges(path, size)
    if offsets is None:
        return [(0, size)]
    spans = [span for name, span in offsets.items() if name not in cached_keys]
    # Check raw uncached payload before gap merging so small non-cached params
    # straddling cached matrices never trigger warming of a cached shard.
    if sum(b - a for a, b in spans) < min_bytes:
        return []
    return _merge_ranges(spans, min_gap)


def _merge_ranges(ranges, min_gap=0):
    """Coalesce overlapping or adjacent [start, end) byte intervals."""
    clean = sorted((a, b) for a, b in ranges if b > a)
    if not clean:
        return []
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + min_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _intersect_ranges(ranges, mask):
    """Return sorted byte intervals present in both sorted interval lists."""
    out = []
    i = j = 0
    while i < len(ranges) and j < len(mask):
        a1, b1 = ranges[i]
        a2, b2 = mask[j]
        lo = max(a1, a2)
        hi = min(b1, b2)
        if hi > lo:
            out.append((lo, hi))
        if b1 <= b2:
            i += 1
        else:
            j += 1
    return out


def _subtract_ranges(ranges, cut):
    """Return sorted byte intervals in ranges with all intervals in cut removed."""
    if not cut:
        return list(ranges)
    out = []
    j = 0
    for a, b in ranges:
        cur = a
        while j < len(cut) and cut[j][1] <= cur:
            j += 1
        k = j
        while k < len(cut) and cut[k][0] < b:
            ca, cb = cut[k]
            if ca > cur:
                out.append((cur, ca))
            cur = max(cur, cb)
            if cur >= b:
                break
            k += 1
        if cur < b:
            out.append((cur, b))
    return out


def _slice_ranges(ranges, limit):
    """Split ordered byte ranges into (prefix up to limit bytes, remaining suffix)."""
    taken = []
    rest = []
    remain = max(0, int(limit))
    for a, b in ranges:
        span = b - a
        if span <= 0:
            continue
        if remain <= 0:
            rest.append((a, b))
        elif span <= remain:
            taken.append((a, b))
            remain -= span
        else:
            mid = a + remain
            taken.append((a, mid))
            rest.append((mid, b))
            remain = 0
    return taken, rest


def _partition_ranges(ranges, parts):
    """Partition non-empty ranges evenly into parts contiguous sub-lists."""
    total = sum(b - a for a, b in ranges)
    if total <= 0:
        return []
    parts = max(1, int(parts))
    if parts == 1:
        return [list(ranges)]
    out = []
    idx = 0
    pos = ranges[0][0]
    for p in range(parts):
        want = total * (p + 1) // parts - total * p // parts
        bucket = []
        while want > 0 and idx < len(ranges):
            a, b = ranges[idx]
            start = max(a, pos)
            take = min(b - start, want)
            if take > 0:
                bucket.append((start, start + take))
                want -= take
                pos = start + take
            if pos >= b:
                idx += 1
                pos = ranges[idx][0] if idx < len(ranges) else pos
        out.append(bucket)
    return out


@lru_cache(maxsize=64)
def _shard_layout(path_str, size, mtime_ns):
    """Cached safetensors tensor offsets for access-order MoE shard warming."""
    spans = _tensor_ranges(path_str, size)
    if not spans:
        return None
    gate_w = down_w = None
    gate_aux = []
    down_aux = []
    post_spans = []
    for key, (a, b) in spans.items():
        if key.endswith((".W_gate_up.weight", ".W_gate_up")):
            gate_w = (a, b)
        elif key.endswith((".W_down.weight", ".W_down")):
            down_w = (a, b)
        elif ".W_gate_up." in key and not key.endswith((".comfy_quant", ".weight_codebook", ".weight_scale_2", ".weight_lut5", ".weight_lut3", ".weight_lut_v1", ".weight_lut_v2")):
            gate_aux.append((a, b))
        elif ".W_down." in key and not key.endswith((".comfy_quant", ".weight_codebook", ".weight_scale_2", ".weight_lut5", ".weight_lut3", ".weight_lut_v1", ".weight_lut_v2")):
            down_aux.append((a, b))
        elif ".mlp.merge_linear" in key or ".mlp.shared_" in key or ".mlp.modality_" in key:
            post_spans.append((a, b))
    if gate_w is None or down_w is None:
        return None
    return gate_w, down_w, tuple(sorted(gate_aux)), tuple(sorted(down_aux)), tuple(_merge_ranges(post_spans))


def _order_shard_ranges(path, ranges, chunk_bytes):
    """Order uncached MoE shard ranges to match run_layer's paired expert access.

    MAGI-2 safetensors shards store W_down and W_gate_up as separate multi-GiB
    tensors, while BankReader consumes matching expert slices from both in
    lockstep. Interleaving synchronized stripes of W_gate_up, W_down and their
    scales ensures that even a partially warmed shard serves both banks hot from
    expert 0 onward instead of stalling on cold mmap faults in the second bank.
    """
    if not ranges:
        return []
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return list(ranges)
    layout = _shard_layout(str(path), st.st_size, st.st_mtime_ns)
    if layout is None:
        return list(ranges)
    gate_w, down_w, gate_aux, down_aux, post_mask = layout
    sorted_ranges = _merge_ranges(ranges)
    gate_r = _intersect_ranges(sorted_ranges, [gate_w])
    down_r = _intersect_ranges(sorted_ranges, [down_w])
    min_bank = max(1, 2 * int(chunk_bytes))
    if (sum(b - a for a, b in gate_r) < min_bank
            or sum(b - a for a, b in down_r) < min_bank):
        return list(ranges)
    banks = [gate_r, down_r]
    for aux in (*gate_aux, *down_aux):
        aux_r = _intersect_ranges(sorted_ranges, [aux])
        if sum(b - a for a, b in aux_r) >= int(chunk_bytes):
            banks.append(aux_r)
    bank_mask = _merge_ranges([span for bank in banks for span in bank])
    other = _subtract_ranges(sorted_ranges, bank_mask)
    post_ranges = _intersect_ranges(other, post_mask)
    pre_ranges = _subtract_ranges(other, post_mask)

    bank_total = sum(b - a for bank in banks for a, b in bank)
    stripe_bytes = max(1, 32 * int(chunk_bytes))
    stripes = max(1, min(64, bank_total // stripe_bytes))
    if stripes < 2:
        return pre_ranges + [span for bank in banks for span in bank] + post_ranges

    bank_parts = [_partition_ranges(bank, stripes) for bank in banks]
    ordered = list(pre_ranges)
    for s in range(stripes):
        for parts in bank_parts:
            ordered.extend(parts[s])
    ordered.extend(post_ranges)
    return ordered


def _split_ranges(ranges, parts, limit):
    """Truncate merged byte ranges to limit bytes and partition evenly across parts."""
    clipped, _ = _slice_ranges(ranges, limit)
    total = sum(b - a for a, b in clipped)
    if total <= 0:
        return []
    if parts <= 1 or total < 2 * _WARM_CHUNK_BYTES:
        return [clipped]
    return [bucket for bucket in _partition_ranges(clipped, parts) if bucket]


@dataclass
class _ActiveWarm:
    path: Path
    cancel: threading.Event
    futures: list
    remaining: int
    hold_queued: bool = False


class ShardWarmer:
    """Read ahead into the OS page cache using one 4 MiB buffer per worker."""
    def __init__(self, enabled, *, workers=2, chunk_bytes=_WARM_CHUNK_BYTES,
                 reserve_bytes=_WARM_RESERVE_BYTES, min_bytes=_MIN_WARM_BYTES,
                 available_fn=_readahead_capacity):
        self.enabled = bool(enabled)
        self.workers = max(1, int(workers))
        self.chunk_bytes = int(chunk_bytes)
        self.reserve_bytes = int(reserve_bytes)
        self.min_bytes = int(min_bytes)
        self._available_fn = available_fn
        self._pool = None
        self._evict_pool = None
        self._lock = threading.Lock()
        self._local = threading.local()
        self._closed = False
        self._active = None    # _ActiveWarm
        self._queued = None    # (path, ranges, current_bytes)
        self._deferred = None  # (path, ordered_ranges, warmed_bytes, ready)
        self._current_path = None
        self._current_rem = 0

    def __enter__(self):
        if self.enabled:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="magi-warm")
            self._evict_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-evict")
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            self._queued = None
            self._deferred = None
            active = self._active
        if active is not None:
            active.cancel.set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._evict_pool is not None:
            self._evict_pool.shutdown(wait=True, cancel_futures=False)
            self._evict_pool = None
        with self._lock:
            self._active = None
        self._local = threading.local()

    def _read_worker(self, active, blocks, cursor, job_lock):
        buf = getattr(self._local, "buf", None)
        if buf is None or len(buf) != self.chunk_bytes:
            buf = memoryview(bytearray(self.chunk_bytes))
            self._local.buf = buf
        fadvise = getattr(os, "posix_fadvise", None)
        willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
        sequential = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
        lookahead = _WARM_LOOKAHEAD_CHUNKS * self.chunk_bytes
        try:
            with open(active.path, "rb", buffering=0) as f:
                fd = f.fileno()
                if fadvise is not None and sequential is not None:
                    try:
                        fadvise(fd, 0, 0, sequential)
                    except OSError:
                        pass
                can_advise = fadvise is not None and willneed is not None
                file_pos = 0
                while not active.cancel.is_set():
                    with job_lock:
                        idx = cursor[0]
                        if idx >= len(blocks):
                            break
                        cursor[0] = idx + 1
                    for a, b in blocks[idx]:
                        if active.cancel.is_set():
                            break
                        if a != file_pos:
                            f.seek(a)
                            file_pos = a
                        pos = a
                        advise_end = a
                        while pos < b and not active.cancel.is_set():
                            if can_advise:
                                target = min(b, pos + lookahead)
                                if target > advise_end:
                                    try:
                                        fadvise(fd, advise_end, target - advise_end, willneed)
                                    except OSError:
                                        can_advise = False
                                    advise_end = target
                            take = min(self.chunk_bytes, b - pos)
                            n = f.readinto(buf[:take])
                            if not n:
                                break
                            pos += n
                            file_pos += n
        except OSError:
            pass
        finally:
            with self._lock:
                active.remaining -= 1
                if active.remaining == 0:
                    if self._active is active:
                        self._active = None
                    if not self._closed and not active.hold_queued:
                        if self._deferred is not None and self._deferred[3]:
                            dpath, dranges, dwarmed, _ = self._deferred
                            self._deferred = None
                            self._submit_locked(dpath, dranges, 0, ordered=True, prior_warmed=dwarmed)
                        elif self._queued is not None:
                            queued = self._queued
                            self._queued = None
                            self._submit_locked(*queued)

    def _submit_locked(self, path, ranges, current_bytes, *, ordered=False, prior_warmed=0):
        if self._pool is None or self._closed or not ranges:
            return
        total = sum(b - a for a, b in ranges)
        if total < self.min_bytes:
            return
        try:
            avail = self._available_fn()
        except Exception:
            return
        ordered_ranges = list(ranges) if ordered else _order_shard_ranges(path, ranges, self.chunk_bytes)
        budget = avail - current_bytes - prior_warmed - self.reserve_bytes
        if budget < self.min_bytes:
            # On modest RAM, remember this shard so it can warm immediately once
            # progressive eviction or finish_layer frees current_bytes.
            if current_bytes > 0:
                self._deferred = (path, ordered_ranges, prior_warmed, False)
            return
        if budget < total:
            taken, remainder = _slice_ranges(ordered_ranges, budget)
            taken_bytes = sum(b - a for a, b in taken)
            if taken_bytes < self.min_bytes:
                if current_bytes > 0:
                    self._deferred = (path, ordered_ranges, prior_warmed, False)
                return
            rem_bytes = sum(b - a for a, b in remainder)
            if current_bytes > 0 and rem_bytes >= self.min_bytes:
                self._deferred = (path, remainder, prior_warmed + taken_bytes, False)
            elif self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
            work_ranges, work_limit = taken, taken_bytes
        else:
            if self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
            work_ranges, work_limit = ordered_ranges, total
        block_bytes = max(1, 8 * self.chunk_bytes)
        num_blocks = max(self.workers, (work_limit + block_bytes - 1) // block_bytes)
        blocks = _split_ranges(work_ranges, num_blocks, work_limit)
        if not blocks:
            return
        num_workers = min(self.workers, len(blocks))
        active = _ActiveWarm(path=path, cancel=threading.Event(), futures=[], remaining=num_workers)
        cursor = [0]
        job_lock = threading.Lock()
        self._active = active
        active.futures = [
            self._pool.submit(self._read_worker, active, blocks, cursor, job_lock)
            for _ in range(num_workers)
        ]

    def schedule(self, path, ranges, current_bytes=0):
        """Start warming path now, or queue it immediately behind the active warm."""
        if not self.enabled or self._pool is None or not ranges:
            return
        path = Path(path)
        with self._lock:
            if self._closed:
                return
            if self._active is None:
                if self._deferred is not None and self._deferred[0] != path:
                    self._deferred = None
                self._submit_locked(path, ranges, current_bytes)
            elif self._active.path != path:
                self._queued = (path, ranges, current_bytes)

    def set_current(self, path, current_bytes):
        """Record the active layer shard's uncached resident byte budget for progressive eviction."""
        path = Path(path)
        with self._lock:
            self._current_path = path
            self._current_rem = max(0, int(current_bytes))

    def _evict_ranges_and_wake(self, path, ranges, nbytes):
        evict_ranges(path, ranges)
        with self._lock:
            if self._closed:
                return
            if self._current_path == path:
                self._current_rem = max(0, self._current_rem - nbytes)
                cur_rem = self._current_rem
            else:
                return
            if self._deferred is not None and self._deferred[0] != path and self._active is None:
                dpath, dranges, dwarmed, _ = self._deferred
                rem_total = sum(b - a for a, b in dranges)
                try:
                    avail = self._available_fn()
                except Exception:
                    return
                budget = avail - cur_rem - dwarmed - self.reserve_bytes
                # Resume deferred warming once enough current-shard pages have been
                # dropped to warm a meaningful chunk (or the full remainder).
                if budget >= min(rem_total, max(self.min_bytes, _PROGRESSIVE_EVICT_BYTES)):
                    self._deferred = None
                    self._submit_locked(dpath, dranges, cur_rem, ordered=True, prior_warmed=dwarmed)

    def evict_consumed(self, path, ranges, nbytes):
        """Asynchronously evict already-staged byte ranges of path and wake deferred warming."""
        if not self.enabled or not ranges or nbytes <= 0:
            return
        path = Path(path)
        with self._lock:
            if self._closed or self._evict_pool is None:
                return
            pool = self._evict_pool
        pool.submit(self._evict_ranges_and_wake, path, tuple(ranges), int(nbytes))

    def finish_layer(self, path, *, evict=False):
        """Stop any still-running warm of path, then optionally evict its clean pages."""
        path = Path(path)
        to_wait = None
        held = False
        with self._lock:
            if self._current_path == path:
                self._current_path = None
                self._current_rem = 0
            if self._active is not None and self._active.path == path:
                self._active.cancel.set()
                if evict:
                    self._active.hold_queued = True
                    held = True
                to_wait = list(self._active.futures)
            if self._queued is not None and self._queued[0] == path:
                self._queued = None
            if self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
        if to_wait is not None:
            for fut in to_wait:
                fut.result()
        if evict:
            with self._lock:
                needs_sync = (
                    held
                    or self._evict_pool is None
                    or self._closed
                    or (self._deferred is not None and self._deferred[0] != path)
                )
            if not needs_sync:
                self._evict_pool.submit(evict_file, path)
                return
            evict_file(path)
            with self._lock:
                if self._closed:
                    return
                if self._deferred is not None and self._deferred[0] != path:
                    dpath, dranges, dwarmed, _ = self._deferred
                    if self._active is None:
                        self._deferred = None
                        self._submit_locked(dpath, dranges, 0, ordered=True, prior_warmed=dwarmed)
                    else:
                        self._deferred = (dpath, dranges, dwarmed, True)
                elif held and self._active is None and self._queued is not None:
                    qpath, qranges, _ = self._queued
                    self._queued = None
                    self._submit_locked(qpath, qranges, 0)


class PinnedStaging:
    """Two-slot reusable pinned host slab for BankReader H2D copies.

    Avoids per-span cudaHostAlloc/free churn while keeping pinned RAM bounded
    to two expert batches across the entire sampling run. Uses bounded C
    pread/memcpy workers to bypass Linux mmap page-fault/munmap overhead and
    avoid PyTorch OpenMP thread oversubscription inside CPU-quota containers.
    """
    def __init__(self):
        self._slabs = [None, None]
        self._events = [None, None]
        # Two reusable device transfer slabs across all CUDA devices: ComfyUI enables
        # cudaMallocAsync by default, which never reuses buffers allocated on the copy
        # stream and freed on the compute stream (causing multi-GiB pool leaks & OOM).
        self._gpu_slabs = [None, None]
        self._gpu_events = [None, None]
        self._next = 0
        self._pageable = False
        self._pool = None
        self._copy_pool = None
        self._io_pool = None
        self._copy_workers = _staging_copy_workers()
        self._io_workers = _direct_io_workers()
        self._win_reader = None

    def _get_pool(self):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-read")
        return self._pool

    def _get_copy_pool(self):
        if self._copy_workers > 1 and self._copy_pool is None:
            self._copy_pool = ThreadPoolExecutor(
                max_workers=self._copy_workers, thread_name_prefix="magi-copy"
            )
        return self._copy_pool

    def _get_io_pool(self):
        if self._io_workers > 1 and self._io_pool is None:
            self._io_pool = ThreadPoolExecutor(
                max_workers=self._io_workers, thread_name_prefix="magi-dio"
            )
        return self._io_pool

    def _clear_buffers(self):
        for ev in self._events:
            if ev is not None:
                ev.synchronize()
        for ev in self._gpu_events:
            if ev is not None:
                ev.synchronize()
        self._slabs = [None, None]
        self._events = [None, None]
        self._gpu_slabs = [None, None]
        self._gpu_events = [None, None]

    def _gpu_slab(self, slot, nbytes, device, stream):
        """The slot's device buffer, once the work that read it has run."""
        ev, slab = self._gpu_events[slot], self._gpu_slabs[slot]
        self._gpu_events[slot] = None
        if slab is None or slab.numel() < nbytes:
            if ev is not None:
                ev.synchronize()
            self._gpu_slabs[slot] = slab = None
            slab = self._gpu_slabs[slot] = torch.empty(nbytes, dtype=torch.uint8, device=device)
        elif ev is not None:
            stream.wait_event(ev)
        return slab[:nbytes]

    def consumed(self, ready, stream):
        """Mark the end, on `stream`, of the work reading the batch `ready` announced."""
        for slot, ev in enumerate(self._events):
            if ev is ready and self._gpu_slabs[slot] is not None:
                self._gpu_events[slot] = stream.record_event()

    def gpu_slab_ptr(self, ready):
        """Return the active reusable GPU slab storage address for `ready`, or None."""
        for slot, ev in enumerate(self._events):
            if ev is ready:
                slab = self._gpu_slabs[slot]
                return slab.untyped_storage().data_ptr() if slab is not None else None
        return None

    def _submit_windows_reads(self, ranges, slab, slab_ptr, stats, fallback):
        if not ranges:
            return
        try:
            if slab is None:
                raise RuntimeError("staging slab unavailable")
            if self._win_reader is None:
                self._win_reader = WindowsReadPool(win_read_threads())
            errors = self._win_reader.read_ranges(
                [
                    (path, off, slab_ptr + slab_off, nb)
                    for slab_off, path, off, nb, _ in ranges
                ],
                win_read_chunk_bytes(),
            )
        except Exception as exc:
            errors = [(i, str(exc)) for i in range(len(ranges))]
        if errors:
            logging.getLogger(__name__).warning(
                "MAGI-2 Windows parallel read failed for %d range(s), using mmap fallback: %s",
                len(errors), errors[0][1],
            )
        failed = {idx for idx, _ in errors}
        for idx, (slab_off, _path, _off, nb, t) in enumerate(ranges):
            if idx in failed:
                fallback.append((slab_off, t))
                if stats is not None:
                    stats.disk_bytes = max(0, stats.disk_bytes - nb)

    def stage_to(self, groups, device, stream, *, file_specs=None, fds=None, direct=False,
                 readers=None, reuse_gpu_slabs=None, stats=None):
        slot = self._next & 1
        self._next += 1
        prev = self._events[slot]
        if prev is not None:
            prev.synchronize()
            self._events[slot] = None
        target_dev = torch.device(device)
        if reuse_gpu_slabs is None:
            reuse_gpu_slabs = target_dev.type == "cuda"
        pad_direct = direct or (readers is not None and any(r.direct_active for r in readers.values()))
        total = 0
        for group in groups:
            for t in group:
                if t.device.type == "cpu" and t.nbytes and not t.is_pinned():
                    total = ((total + 255) & ~255) + t.nbytes + (3 * _DIRECT_BLOCK if pad_direct else 0)
        slab = self._slabs[slot]
        if total and not self._pageable and (slab is None or slab.numel() < total):
            try:
                self._slabs[slot] = slab = None
                slab = torch.empty(total, dtype=torch.uint8, device='cpu', pin_memory=True)
                self._slabs[slot] = slab
            except (RuntimeError, MemoryError) as error:
                self._clear_buffers()
                self._pageable = True
                logging.getLogger(__name__).warning(
                    "MAGI-2 could not pin the transfer buffer. Using pageable copies: %s", error)
        if self._pageable:
            with torch.cuda.device(device), torch.cuda.stream(stream):
                out = tuple(
                    [t if t.device == target_dev else t.to(device, non_blocking=t.is_pinned())
                     for t in group]
                    for group in groups
                )
                return out, stream.record_event()
        slab_ptr = slab.data_ptr() if slab is not None else 0
        copy_pool = self._get_copy_pool() if (_LIBC_PREAD is not None or _LIBC_MEMCPY is not None) else None
        nw = self._copy_workers
        offset = 0
        has_unaligned = False
        plan = []
        futs = []
        fallback_copies = []
        win_reads = []
        for gi, group in enumerate(groups):
            gspecs = file_specs[gi] if (file_specs is not None and file_specs[gi] is not None) else None
            gplan = []
            for ti, t in enumerate(group):
                if target_dev.type == "cuda" and t.device == target_dev:
                    gplan.append(("device", 0, 0, None, None, t))
                    continue
                if t.device.type == "cpu" and t.nbytes and t.is_pinned():
                    # Already page-locked in HostCache: zero double-copy bounce!
                    # Stream straight over PCIe DMA on the transfer stream.
                    gplan.append(("pinned", 0, t.nbytes, t.dtype, t.shape, t))
                    if stats is not None:
                        stats.pinned_bytes += t.nbytes
                    continue
                if t.device.type == "cpu" and t.nbytes:
                    offset = (offset + 255) & ~255
                    nb = t.nbytes
                    spec = gspecs[ti] if gspecs is not None else None
                    reader = readers.get(spec[0]) if (spec is not None and readers is not None) else None
                    fd = fds.get(spec[0]) if (spec is not None and fds is not None) else None
                    lead = spec[1] % _DIRECT_BLOCK if spec is not None else 0
                    if (
                        _WIN_READ_ENABLED
                        and spec is not None
                        and spec[2] == nb
                        and nb >= WIN_READ_MIN_BYTES
                        and slab_ptr
                    ):
                        # Read directly into the pinned slab from a worker pool.
                        win_reads.append((offset, spec[0], spec[1], nb, t))
                        gplan.append(("slab", offset, nb, t.dtype, t.shape, None))
                        offset += nb
                        if stats is not None:
                            stats.disk_bytes += nb
                            stats.o_direct_fallback = True
                        continue
                    if reader is not None and spec[2] == nb:
                        # Zero-CPU-copy O_DIRECT straight into the pinned aligned window for ALL
                        # large tensors, including odd-offset uint8 banks (sn_qtip_l12). When
                        # lead % max(4, elem_size) != 0, DMA the unaligned pinned slice straight
                        # into a 256-byte-aligned GPU slab offset (zero CPU memcpy, zero mmap!).
                        if reader.direct_active and nb >= 65536:
                            window = -(-(slab_ptr + offset) // _DIRECT_BLOCK) * _DIRECT_BLOCK
                            offset = window - slab_ptr + lead
                            try:
                                reader.read_into_aligned_ptr(spec[1], nb, window, lead)
                                if stats is not None:
                                    stats.disk_bytes += nb
                            except OSError:
                                fallback_copies.append((offset, t))
                            if lead % max(4, t.element_size()) == 0:
                                gplan.append(("slab", offset, nb, t.dtype, t.shape, None))
                            else:
                                gplan.append(("slab_unaligned", offset, nb, t.dtype, t.shape, None))
                                has_unaligned = True
                            offset = window - slab_ptr + -(-(lead + nb) // _DIRECT_BLOCK) * _DIRECT_BLOCK
                            continue
                        try:
                            reader.read_into_ptr(spec[1], nb, slab_ptr + offset)
                            if stats is not None:
                                stats.disk_bytes += nb
                        except OSError:
                            fallback_copies.append((offset, t))
                        gplan.append(("slab", offset, nb, t.dtype, t.shape, None))
                        offset += nb
                        continue
                    if direct and fd is not None and spec[2] == nb and nb >= 65536:
                        # Read whole blocks into a block-aligned window. The
                        # tensor starts `lead` bytes into it.
                        window = -(-(slab_ptr + offset) // _DIRECT_BLOCK) * _DIRECT_BLOCK
                        file_off, need = spec[1] - lead, lead + nb
                        offset = window - slab_ptr + lead
                        ch = max(1024**2, -(-need // nw // _DIRECT_BLOCK) * _DIRECT_BLOCK)
                        for o in range(0, need, ch):
                            args = fd, window + o, min(ch, need - o), file_off + o
                            if copy_pool is not None:
                                futs.append((copy_pool.submit(_pread_direct, *args), offset, t))
                            else:
                                try:
                                    _pread_direct(*args)
                                except OSError:
                                    fallback_copies.append((offset, t))
                                    break
                        if stats is not None:
                            stats.disk_bytes += nb
                        if lead % max(4, t.element_size()) == 0:
                            gplan.append(("slab", offset, nb, t.dtype, t.shape, None))
                        else:
                            gplan.append(("slab_unaligned", offset, nb, t.dtype, t.shape, None))
                            has_unaligned = True
                        offset = window - slab_ptr + -(-need // _DIRECT_BLOCK) * _DIRECT_BLOCK
                        continue
                    if fd is not None and not direct and _LIBC_PREAD is not None and spec[2] == nb:
                        file_off = spec[1]
                        if copy_pool is not None and nb >= _PARALLEL_COPY_MIN_BYTES:
                            ch = ((nb + nw - 1) // nw + 4095) & ~4095
                            o = 0
                            while o < nb:
                                sz = min(ch, nb - o)
                                futs.append((
                                    copy_pool.submit(_pread_exact, fd, slab_ptr + offset + o, sz, file_off + o),
                                    offset, t,
                                ))
                                o += sz
                        else:
                            try:
                                _pread_exact(fd, slab_ptr + offset, nb, file_off)
                            except OSError:
                                fallback_copies.append((offset, t))
                        if stats is not None:
                            stats.disk_bytes += nb
                    elif _LIBC_MEMCPY is not None and t.is_contiguous():
                        src_ptr = t.data_ptr()
                        if copy_pool is not None and nb >= _PARALLEL_COPY_MIN_BYTES:
                            ch = ((nb + nw - 1) // nw + 4095) & ~4095
                            o = 0
                            while o < nb:
                                sz = min(ch, nb - o)
                                futs.append((
                                    copy_pool.submit(_LIBC_MEMCPY, slab_ptr + offset + o, src_ptr + o, sz),
                                    offset, t,
                                ))
                                o += sz
                        else:
                            _LIBC_MEMCPY(slab_ptr + offset, src_ptr, nb)
                        if stats is not None:
                            stats.pageable_bytes += nb
                    else:
                        fallback_copies.append((offset, t))
                        if stats is not None:
                            stats.pageable_bytes += nb
                    gplan.append(("slab", offset, nb, t.dtype, t.shape, None))
                    offset += nb
                else:
                    gplan.append(("other", 0, 0, None, None, t))
            plan.append(gplan)
        if futs:
            failed_offsets = set()
            for fut, off, t in futs:
                try:
                    fut.result()
                except OSError:
                    if off not in failed_offsets:
                        failed_offsets.add(off)
                        fallback_copies.append((off, t))
        self._submit_windows_reads(win_reads, slab, slab_ptr, stats, fallback_copies)
        for off, t in fallback_copies:
            slab[off:off + t.nbytes].copy_(t.contiguous().view(torch.uint8).reshape(-1))
        with torch.cuda.device(device), torch.cuda.stream(stream):
            if reuse_gpu_slabs:
                if has_unaligned:
                    # Re-pack every staged tensor onto 256-byte-aligned GPU slab offsets via direct
                    # async H2D DMA from the pinned host slab (zero CPU copy, zero GPU-to-GPU copy!).
                    gpu_off = 0
                    item_offsets = []
                    for gplan in plan:
                        for kind, off, nb, dtype, shape, t in gplan:
                            if kind in ("slab", "slab_unaligned", "pinned") and nb:
                                gpu_off = (gpu_off + 255) & ~255
                                item_offsets.append(gpu_off)
                                gpu_off += nb
                    gpu_slab = self._gpu_slab(slot, gpu_off, device, stream) if gpu_off else None
                    off_iter = iter(item_offsets)
                    out_groups = []
                    for gplan in plan:
                        g_out = []
                        for kind, off, nb, dtype, shape, t in gplan:
                            if kind in ("slab", "slab_unaligned"):
                                goff = next(off_iter)
                                dst_u8 = gpu_slab[goff:goff + nb]
                                dst_u8.copy_(slab[off:off + nb], non_blocking=True)
                                g_out.append(dst_u8.view(dtype).view(shape))
                            elif kind == "pinned":
                                if nb:
                                    goff = next(off_iter)
                                    dst = gpu_slab[goff:goff + nb].view(dtype).view(shape)
                                    dst.copy_(t, non_blocking=True)
                                    g_out.append(dst)
                                else:
                                    g_out.append(t.to(device, non_blocking=True))
                            elif kind == "device":
                                g_out.append(t)
                            else:
                                g_out.append(t.to(device, non_blocking=False))
                        out_groups.append(g_out)
                    out = tuple(out_groups)
                else:
                    gpu_off = offset
                    pinned_offsets = []
                    for gplan in plan:
                        for kind, off, nb, dtype, shape, t in gplan:
                            if kind == "pinned" and nb:
                                gpu_off = (gpu_off + 255) & ~255
                                pinned_offsets.append(gpu_off)
                                gpu_off += nb
                    gpu_slab = self._gpu_slab(slot, gpu_off, device, stream) if gpu_off else None
                    if offset:
                        gpu_slab[:offset].copy_(slab[:offset], non_blocking=True)
                    pin_iter = iter(pinned_offsets)
                    out_groups = []
                    for gplan in plan:
                        g_out = []
                        for kind, off, nb, dtype, shape, t in gplan:
                            if kind == "slab":
                                g_out.append(gpu_slab[off:off + nb].view(dtype).view(shape))
                            elif kind == "pinned":
                                if nb:
                                    poff = next(pin_iter)
                                    dst = gpu_slab[poff:poff + nb].view(dtype).view(shape)
                                    dst.copy_(t, non_blocking=True)
                                    g_out.append(dst)
                                else:
                                    g_out.append(t.to(device, non_blocking=True))
                            elif kind == "device":
                                g_out.append(t)
                            else:
                                g_out.append(t.to(device, non_blocking=False))
                        out_groups.append(g_out)
                    out = tuple(out_groups)
            else:
                gpu_slab = slab[:offset].to(device, non_blocking=True) if (offset and not has_unaligned) else None
                out = tuple(
                    [
                        (
                            gpu_slab[off:off + nb].view(dtype).view(shape)
                            if (kind == "slab" and gpu_slab is not None)
                            else slab[off:off + nb].to(device, non_blocking=True).view(dtype).view(shape)
                        ) if kind in ("slab", "slab_unaligned")
                        else (
                            t.to(device, non_blocking=True) if kind == "pinned"
                            else (t if kind == "device" else t.to(device, non_blocking=False))
                        )
                        for kind, off, nb, dtype, shape, t in gplan
                    ]
                    for gplan in plan
                )
            ready = stream.record_event()
        self._events[slot] = ready
        return out, ready

    def clear(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._copy_pool is not None:
            self._copy_pool.shutdown(wait=True, cancel_futures=True)
            self._copy_pool = None
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True, cancel_futures=True)
            self._io_pool = None
        if self._win_reader is not None:
            self._win_reader.close()
            self._win_reader = None
        self._clear_buffers()


class BankReader:
    """Pipeline file reads, host-to-device transfer and expert execution.

    The producer owns one copy stream for the layer. The main thread waits
    only for the current batch, and records the consuming stream so CUDA's
    allocator cannot reuse a buffer before the GEMM input has been decoded.
    Supports pre-Attention Head-0 prefetch via ``prefetch_span`` and automatic
    O_DIRECT aligned pread with transparent buffered fallback.
    """
    def __init__(self, gate, down, device, prefetch, staging=None, *, on_consumed=None, stats=None):
        self.gate, self.down = gate, down
        self.device = torch.device(device)
        self._on_device = (
            (gate.all_on_device(self.device) if callable(getattr(gate, "all_on_device", None))
             else all(t.device == self.device for t in gate.parts))
        ) and (
            (down.all_on_device(self.device) if callable(getattr(down, "all_on_device", None))
             else all(t.device == self.device for t in down.parts))
        )
        self.stream = _copy_stream(self.device) if (
            prefetch and self.device.type == "cuda") else None
        self._staging = staging
        self._owns_staging = False
        self.pool = None
        self._pending = None
        self._prefetched_span = None
        self._fds = {}
        self._readers = {}
        self._unified = _unified_memory(self.device)
        self._direct_mode = _o_direct_mode()
        self._direct = (
            hasattr(os, "O_DIRECT")
            and _LIBC_PREAD is not None
            and (self._unified or self._direct_mode != "0")
        )
        self._on_consumed = on_consumed
        self._evict_pending = {}  # path_str -> [list_of_(a,b), total_bytes]
        self._stats = stats

    def __enter__(self):
        if self.stream is not None and not self._on_device:
            if self._staging is None:
                self._staging = PinnedStaging()
                self._owns_staging = True
            self.pool = self._staging._get_pool()
            if _LIBC_PREAD is not None:
                io_pool = self._staging._get_io_pool()
                for bank in (self.gate, self.down):
                    for spec in (getattr(bank, "_file_parts", None) or ()):
                        if spec is not None and spec[0] not in self._fds:
                            if self._unified:
                                # Preserve DGX Spark's strict O_DIRECT open semantics (also tested by
                                # test_unified_memory.py): skip fd if filesystem rejects O_DIRECT.
                                try:
                                    self._fds[spec[0]] = os.open(
                                        spec[0], os.O_RDONLY | (os.O_DIRECT if self._direct else 0))
                                    if self._stats is not None:
                                        self._stats.o_direct_active = self._stats.o_direct_active or self._direct
                                except OSError:
                                    if self._stats is not None:
                                        self._stats.o_direct_fallback = True
                            else:
                                try:
                                    dr = DirectAlignedReader(
                                        spec[0],
                                        mode=self._direct_mode,
                                        workers=_direct_io_workers(),
                                        pool=io_pool,
                                    )
                                    self._readers[spec[0]] = dr
                                    if dr._fd is not None:
                                        self._fds[spec[0]] = dr._fd
                                    if self._stats is not None:
                                        if dr.direct_active:
                                            self._stats.o_direct_active = True
                                        else:
                                            self._stats.o_direct_fallback = True
                                except OSError:
                                    pass
        return self

    def prefetch_span(self, span):
        """Start asynchronous staging of `span` (e.g. Head 0 before Attention runs)."""
        if self.pool is None or self._on_device or self._pending is not None:
            return False
        self._prefetched_span = span
        self._pending = self.pool.submit(self._stage, span)
        if self._stats is not None:
            self._stats.head0_prefetches += 1
        return True

    def _drain_pending(self):
        pending = self._pending
        self._pending = None
        self._prefetched_span = None
        if pending is not None and not pending.cancel():
            try:
                pending.result()
            except BaseException:
                pass

    def _flush_consumed(self, force=False):
        if self._on_consumed is None or not self._evict_pending:
            return
        for path_str in list(self._evict_pending):
            ranges, total = self._evict_pending[path_str]
            if ranges and (force or total >= _PROGRESSIVE_EVICT_BYTES):
                merged = _merge_ranges(ranges)
                self._evict_pending[path_str] = ([], 0)
                self._on_consumed(path_str, merged, total)

    def __exit__(self, *exc):
        self._drain_pending()
        self._flush_consumed(force=True)
        self._evict_pending.clear()
        self.pool = None
        closed_fds = set()
        for dr in self._readers.values():
            if dr._fd is not None:
                closed_fds.add(dr._fd)
            dr.close()
        self._readers.clear()
        for fd in self._fds.values():
            if fd not in closed_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._fds.clear()
        if self._owns_staging and self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _transfer(self, span):
        a, b = span
        pin = self.stream is not None and not self._on_device
        return tuple([t if t.device == self.device else t.to(self.device, non_blocking=pin)
                      for t in bank.read(a, b, pin)]
                     for bank in (self.gate, self.down))

    @torch.inference_mode()
    def _stage(self, span):
        a, b = span
        groups = (self.gate.read(a, b, False), self.down.read(a, b, False))
        # Fast-path for VRAM-resident heads: zero staging slab, zero transfer stream!
        if self.device.type == "cuda" and all(t.device == self.device for g in groups for t in g):
            return groups, None
        file_specs = None
        if self._fds or self._readers or _WIN_READ_ENABLED:
            file_specs = (self.gate.read_file_specs(a, b), self.down.read_file_specs(a, b))
        any_file_spec = file_specs is not None and any(
            spec is not None for specs in file_specs if specs for spec in specs
        )
        extra = {}
        if self._unified:
            extra["reuse_gpu_slabs"] = True
        if self._stats is not None:
            extra["stats"] = self._stats
        if any_file_spec:
            use_direct = self._direct if self._unified else any(
                r.direct_active for r in self._readers.values()
            )
            res = self._staging.stage_to(
                groups, self.device, self.stream,
                file_specs=file_specs, fds=self._fds, direct=use_direct,
                readers=self._readers if self._readers else None,
                **extra,
            )
            if self._on_consumed is not None and not use_direct:
                for specs in file_specs:
                    if not specs:
                        continue
                    for spec in specs:
                        if spec is not None and spec[2] >= 65536:
                            path_str, off, nb = spec
                            entry = self._evict_pending.get(path_str)
                            if entry is None:
                                self._evict_pending[path_str] = ([(off, off + nb)], nb)
                            else:
                                entry[0].append((off, off + nb))
                                self._evict_pending[path_str] = (entry[0], entry[1] + nb)
                self._flush_consumed(force=False)
            return res
        return self._staging.stage_to(groups, self.device, self.stream, **extra)

    def batches(self, spans):
        if not spans:
            self._drain_pending()
            return
        if self.pool is None:
            self._drain_pending()
            for span in spans:
                yield self._transfer(span)
            return
        consumer = torch.cuda.current_stream(self.device)
        if self._pending is not None and self._prefetched_span == spans[0]:
            self._prefetched_span = None
        else:
            self._drain_pending()
            self._pending = self.pool.submit(self._stage, spans[0])
        try:
            for i in range(len(spans)):
                pending = self._pending
                self._pending = None
                t_wait = time.perf_counter() if self._stats is not None else 0.0
                batch, ready = pending.result()
                if self._stats is not None:
                    self._stats.wait_seconds += time.perf_counter() - t_wait
                if i + 1 < len(spans):
                    self._pending = self.pool.submit(self._stage, spans[i+1])
                if ready is not None:
                    consumer.wait_event(ready)
                    slab_ptr = self._staging.gpu_slab_ptr(ready)
                    for group in batch:
                        for t in group:
                            if t.is_cuda and (slab_ptr is None or t.untyped_storage().data_ptr() != slab_ptr):
                                t.record_stream(consumer)
                try:
                    yield batch
                finally:
                    del batch
                    if ready is not None:
                        self._staging.consumed(ready, consumer)
        finally:
            self._drain_pending()
