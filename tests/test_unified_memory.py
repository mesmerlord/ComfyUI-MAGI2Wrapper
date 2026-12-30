"""GPUs that allocate from system RAM (DGX Spark): one memory budget, direct reads, reused buffers."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import weights
from backend.memory import _UNIFIED_RESERVE_GIB, plan_clip, requested_limits
from backend.weights import BankReader, HostCache, Matrix, PinnedStaging, _GIB, to_device

BLOCK = weights._DIRECT_BLOCK


def unified(value=True):
    return patch("backend.weights._unified_memory", return_value=value)


class DetectionTests(unittest.TestCase):
    def test_only_an_integrated_cuda_device_counts(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertFalse(weights._unified_memory("cuda:0"))
        for integrated in (True, False):
            with (patch("torch.cuda.is_available", return_value=True),
                  patch("torch.cuda.device_count", return_value=1),
                  patch("torch.cuda.current_device", return_value=0),
                  patch("torch.cuda.get_device_properties", return_value=Mock(is_integrated=integrated))):
                self.assertEqual(weights._unified_memory("cuda"), integrated)
                self.assertEqual(weights._unified_memory("cuda:0"), integrated)
                self.assertFalse(weights._unified_memory("cuda:1"))
                self.assertFalse(weights._unified_memory("cpu"))


class BudgetTests(unittest.TestCase):
    def test_page_cache_counts_as_free_only_when_memory_is_shared(self):
        with (patch("backend.weights._available_ram", return_value=100 * _GIB),
              patch("torch.cuda.mem_get_info", return_value=(10 * _GIB, 120 * _GIB)),
              patch("torch.cuda.memory_reserved", return_value=0),
              patch("torch.cuda.memory_allocated", return_value=0),
              patch("torch.cuda.get_per_process_memory_fraction", return_value=1.0, create=True)):
            for shared, expected in ((True, 100 * _GIB), (False, 10 * _GIB)):
                with self.subTest(shared=shared), unified(shared):
                    self.assertEqual(weights._cuda_headroom("cuda:0"), expected)

    def test_shared_memory_is_budgeted_once(self):
        with (patch("backend.memory._available_ram", return_value=100 * _GIB),
              patch("backend.memory._cuda_headroom", return_value=100 * _GIB)):
            with patch("backend.memory._unified_memory", return_value=True):
                shared = plan_clip(requested_limits(), 27_500, "cuda:0")
            with patch("backend.memory._unified_memory", return_value=False):
                discrete = plan_clip(requested_limits(), 27_500, "cuda:0")
        self.assertEqual(shared.ram_cache_gb, 0)
        self.assertGreater(shared.vram_cache_gb, 0)
        self.assertLessEqual(shared.vram_cache_gb, 100 - _UNIFIED_RESERVE_GIB)
        self.assertGreater(discrete.ram_cache_gb, 0)

    def test_dense_weights_are_cached_ahead_of_banks(self):
        kib = 1024
        tensors = {"bank": torch.zeros(64 * kib, dtype=torch.uint8),
                   "dense": torch.zeros(8 * kib, dtype=torch.uint8),
                   "tiny": torch.zeros(16, dtype=torch.uint8)}
        with (tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
              patch("backend.weights._MIN_CACHE_BYTES", kib),
              patch("backend.weights._BANK_BYTES", 32 * kib)):
            path = Path(tmp) / "layer.safetensors"
            save_file(tensors, path)
            handle = Mock()
            handle.get_tensor.side_effect = tensors.__getitem__
            cache = HostCache(0)
            cache.device, cache.vram_remaining = torch.device("cpu"), 68 * kib
            cache.reserve_dense([path])
            self.assertEqual(cache.dense_reserved, 8 * kib)
            cache.get(handle, "bank")  # Would fit, but not beside the dense weights still to come.
            self.assertNotIn("bank", cache.tensors)
            cache.frozen = False
            cache.get(handle, "dense")
            self.assertIn("dense", cache.tensors)
            self.assertEqual(cache.dense_reserved, 0)
            # A cache kept for the next clip does not reserve what it already holds.
            cache.reserve_dense([path])
            self.assertEqual(cache.dense_reserved, 0)


class CopyTests(unittest.TestCase):
    def test_mapped_weights_go_through_ordinary_memory(self):
        for shared in (True, False):
            with self.subTest(shared=shared), unified(shared):
                value = Mock(device=torch.device("cpu"))
                to_device(value, "cuda:0", dtype=torch.bfloat16)
                source = value.clone.return_value if shared else value
                self.assertEqual(value.clone.called, shared)
                source.to.assert_called_once_with("cuda:0", dtype=torch.bfloat16)

    @unittest.skipIf(weights._LIBC_PREAD is None or os.name == "nt", "POSIX pread unavailable")
    def test_direct_pread_reads_whole_blocks_and_stops_at_the_end_of_the_file(self):
        content = os.urandom(2 * BLOCK + 100)
        buffer = torch.zeros(4 * BLOCK, dtype=torch.uint8)
        with tempfile.NamedTemporaryFile() as file:
            file.write(content)
            file.flush()
            weights._pread_direct(file.fileno(), buffer.data_ptr(), len(content), 0)
            self.assertEqual(bytes(buffer[:len(content)].tolist()), content)
            weights._pread_direct(file.fileno(), buffer.data_ptr(), 100, 2 * BLOCK)
            self.assertEqual(bytes(buffer[:100].tolist()), content[2 * BLOCK:])
            with self.assertRaises(OSError):
                weights._pread_direct(file.fileno(), buffer.data_ptr(), 101, 2 * BLOCK)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
@unittest.skipIf(weights._LIBC_PREAD is None or not hasattr(os, "O_DIRECT"), "O_DIRECT unavailable")
class DirectStagingTests(unittest.TestCase):
    def test_direct_batches_match_the_file_and_reuse_two_device_buffers(self):
        experts, spans = 16, [(i, i + 2) for i in range(0, 16, 2)]
        tensors = {"pad": torch.zeros(12, dtype=torch.uint8),  # Banks do not start on a block.
                   "gate": torch.randn(experts, 512, 256).bfloat16(),
                   "down": torch.randn(experts, 256, 256).bfloat16()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer.safetensors"
            save_file(tensors, path)
            with safe_open(path, framework="pt", device="cpu") as handle, unified():
                gate, down = (Matrix(handle, k, tensors[k].shape, source=path) for k in ("gate", "down"))
                staging, buffers, seen = PinnedStaging(), set(), 0
                with (patch("backend.weights._pread_direct", side_effect=weights._pread_direct) as direct,
                      BankReader(gate, down, "cuda", True, staging=staging) as reader):
                    if not reader._fds:
                        self.skipTest("The temporary directory does not support O_DIRECT")
                    for (a, b), batch in zip(spans, reader.batches(spans)):
                        for group, key in zip(batch, ("gate", "down")):
                            self.assertTrue(torch.equal(group[0].cpu(), tensors[key][a:b]))
                        buffers.add(batch[0][0].untyped_storage().data_ptr())
                        seen += 1
                self.assertTrue(direct.called)
                self.assertEqual(seen, len(spans))
                self.assertLessEqual(len(buffers), 2)
                staging.clear()
                self.assertEqual(staging._gpu_slabs, [None, None])


if __name__ == "__main__":
    unittest.main()
