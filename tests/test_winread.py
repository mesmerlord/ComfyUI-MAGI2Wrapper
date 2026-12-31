"""Unit tests for Windows parallel file reads."""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import winread


@unittest.skipUnless(winread.ENABLED, "requires 64-bit Windows")
class WindowsReadPoolTests(unittest.TestCase):
    def test_parallel_reads_match_file(self):
        data = os.urandom(4 * 1024 * 1024 + 12345)
        sizes = [1_500_000, 1_700_123, len(data) - 3_200_123]
        buf = torch.empty(len(data), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blob.bin"
            path.write_bytes(data)
            ranges, pos = [], 0
            for size in sizes:
                ranges.append((str(path), pos, buf.data_ptr() + pos, size))
                pos += size
            pool = winread.WindowsReadPool(4)
            try:
                self.assertEqual(pool.read_ranges(ranges, 512 * 1024), [])
            finally:
                pool.close()
        self.assertEqual(ctypes.string_at(buf.data_ptr(), len(data)), data)

    def test_missing_file_reports_error(self):
        buf = torch.empty(4096, dtype=torch.uint8)
        missing = os.path.join(tempfile.gettempdir(), "magi2-winread-missing-file")
        pool = winread.WindowsReadPool(1)
        try:
            errors = pool.read_ranges([(missing, 0, buf.data_ptr(), 4096)], 4096)
        finally:
            pool.close()
        self.assertEqual([idx for idx, _ in errors], [0])


if __name__ == "__main__":
    unittest.main()
