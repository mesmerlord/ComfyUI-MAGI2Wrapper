"""Concurrent positioned ReadFile reads into pinned host slabs on Windows."""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ENABLED = sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8

# Smaller tensors (e.g. scales) stay on the existing copy path.
WIN_READ_MIN_BYTES = 256 * 1024

_DEFAULT_THREADS_CAP = 16
_DEFAULT_CHUNK_MB = 4.0


def win_read_threads() -> int:
    """Worker count (env: MAGI2_WIN_READ_THREADS)."""
    raw = os.environ.get("MAGI2_WIN_READ_THREADS", "").strip()
    if raw:
        try:
            return max(1, min(64, int(raw)))
        except ValueError:
            pass
    return min(_DEFAULT_THREADS_CAP, max(4, (os.cpu_count() or 8) // 2))


def win_read_chunk_bytes() -> int:
    """Per-read chunk in bytes (env: MAGI2_WIN_READ_CHUNK_MB)."""
    raw = os.environ.get("MAGI2_WIN_READ_CHUNK_MB", "").strip()
    if raw:
        try:
            mb = float(raw)
            if mb > 0:
                return max(256 * 1024, int(mb * 1024 * 1024))
        except ValueError:
            pass
    return int(_DEFAULT_CHUNK_MB * 1024 * 1024)


if ENABLED:
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _CreateFileW = _k32.CreateFileW
    _CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    _CreateFileW.restype = wintypes.HANDLE

    _SetFilePointerEx = _k32.SetFilePointerEx
    _SetFilePointerEx.argtypes = [
        wintypes.HANDLE, ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD,
    ]
    _SetFilePointerEx.restype = wintypes.BOOL

    _ReadFile = _k32.ReadFile
    _ReadFile.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    _ReadFile.restype = wintypes.BOOL

    _CloseHandle = _k32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL

    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _GENERIC_READ = 0x80000000
    _SHARE = 0x1 | 0x2 | 0x4  # READ | WRITE | DELETE
    _OPEN_EXISTING = 3
    _ATTR = 0x80  # FILE_ATTRIBUTE_NORMAL
    _FLAG_SEQUENTIAL = 0x08000000  # FILE_FLAG_SEQUENTIAL_SCAN
    _FILE_BEGIN = 0
    _MAX_READ = 1 << 30


class WindowsReadPool:
    """Thread pool of positioned reads into caller-owned host memory."""

    def __init__(self, workers: int = 8):
        if not ENABLED:
            raise RuntimeError("WindowsReadPool requires 64-bit Windows")
        self.workers = max(1, int(workers))
        self._local = threading.local()
        self._handles = []
        self._handles_lock = threading.Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix="magi-winread"
        )

    def _handle_for(self, path: str):
        handles = getattr(self._local, "handles", None)
        if handles is None:
            handles = {}
            self._local.handles = handles
        handle = handles.get(path)
        if handle is not None:
            return handle
        handle = _CreateFileW(
            path, _GENERIC_READ, _SHARE, None, _OPEN_EXISTING,
            _ATTR | _FLAG_SEQUENTIAL, None,
        )
        if not handle or handle == _INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            raise OSError(err, f"CreateFileW failed for {path}")
        handles[path] = handle
        with self._handles_lock:
            self._handles.append(handle)
        return handle

    def _read_chunk(self, path: str, offset: int, dst: int, nbytes: int):
        handle = self._handle_for(path)
        if not _SetFilePointerEx(handle, int(offset), None, _FILE_BEGIN):
            err = ctypes.get_last_error()
            raise OSError(err, f"SetFilePointerEx failed for {path} at {offset}")
        done = 0
        while done < nbytes:
            want = min(nbytes - done, _MAX_READ)
            got = wintypes.DWORD(0)
            ok = _ReadFile(
                handle, ctypes.c_void_p(dst + done), want, ctypes.byref(got), None
            )
            if not ok:
                err = ctypes.get_last_error()
                raise OSError(err, f"ReadFile failed for {path} at {offset + done}")
            if got.value == 0:
                raise OSError(0, f"Unexpected EOF reading {path} at {offset + done}")
            done += got.value

    def read_ranges(self, ranges, chunk_bytes: int):
        """Read (path, offset, dst_addr, nbytes) ranges; return [(index, error)]."""
        chunk_bytes = max(256 * 1024, int(chunk_bytes))
        jobs = []
        for idx, (path, offset, dst, nbytes) in enumerate(ranges):
            pos = 0
            while pos < nbytes:
                size = min(chunk_bytes, nbytes - pos)
                jobs.append((
                    idx,
                    self._executor.submit(
                        self._read_chunk, path, int(offset) + pos, int(dst) + pos, size
                    ),
                ))
                pos += size
        errors = []
        failed = set()
        for idx, fut in jobs:
            try:
                fut.result()
            except Exception as exc:
                if idx not in failed:
                    failed.add(idx)
                    errors.append((idx, str(exc)))
        return errors

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._handles_lock:
            handles, self._handles = self._handles, []
        for handle in handles:
            try:
                _CloseHandle(handle)
            except Exception:
                pass
