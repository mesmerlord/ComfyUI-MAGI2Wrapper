"""Automatic planning for server workflows imported on smaller GPUs."""
import unittest
from unittest.mock import patch

import torch

from backend.memory import activation_reserve, fit_limits, plan_clip, requested_limits
from backend.session import WeightSession
from backend.weights import Swap, _GIB


class PlanningTests(unittest.TestCase):
    def setUp(self):
        # These plan for mocked discrete cards, also when run on a DGX Spark.
        discrete = patch("backend.memory._unified_memory", return_value=False)
        discrete.start()
        self.addCleanup(discrete.stop)

    def test_server_workflow_fits_capped_consumer_cards(self):
        big = Swap(128, 4096, True, True, 180, 76)
        for capacity in (5, 8, 12, 16, 24, 32, 48, 96):
            for tokens in (27_500, 62_000, 117_000, 230_000):
                with self.subTest(capacity=capacity, tokens=tokens):
                    result = fit_limits(big, tokens, 60, capacity)
                    self.assertLessEqual(result.vram_cache_gb,
                                         max(0, capacity - activation_reserve(tokens)))
                    self.assertLessEqual(result.ram_cache_gb, 34)
                    if capacity <= 8:
                        self.assertLessEqual(result.experts_per_batch, 8)
                        self.assertLessEqual(result.token_chunk, 256)
                    if capacity <= 12:
                        self.assertFalse(result.vram_cache_gb)
        self.assertEqual(fit_limits(big, 27_500, 214, 96), big)

    def test_new_defaults_and_legacy_zero(self):
        auto = requested_limits()
        room = fit_limits(auto, 27_500, 60, 24)
        self.assertGreater(room.ram_cache_gb, 0)
        self.assertGreater(room.vram_cache_gb, 0)
        manual = requested_limits(4, 128, False, False, 0, 0)
        self.assertEqual(fit_limits(manual, 27_500, 214, 96), manual)
        self.assertEqual(fit_limits(auto, 27_500, 11, 5), Swap(8, 256, True, True, 0, 0))
        self.assertLess(fit_limits(auto, 230_000, 60, 32).vram_cache_gb,
                        fit_limits(auto, 27_500, 60, 32).vram_cache_gb)

    def test_reuse_reserves_room_for_decode(self):
        opts = requested_limits()
        cold = fit_limits(opts, 118_000, 214, 24)
        warm = fit_limits(opts, 118_000, 214, 24, retain=True)
        self.assertEqual(cold.vram_cache_gb - warm.vram_cache_gb, 4)
        self.assertEqual(fit_limits(opts, 118_000, 60, 16, retain=True).vram_cache_gb, 0)

    def test_reader_count_respects_cpu_and_memory_caps(self):
        from backend.weights import readahead_workers
        from unittest.mock import Mock
        with (patch("os.sched_getaffinity", create=True, return_value=set(range(24))) as cpus,
              patch("backend.weights._cgroup_cpu_quota", return_value=None) as quota,
              patch("backend.weights._readahead_capacity", return_value=200 * _GIB) as ram,
              patch("backend.weights._cuda_headroom", return_value=24 * _GIB) as gpu):
            # Consumer 24 GiB GPU with roomy multi-core host uses 6 readers (not 8).
            self.assertEqual(readahead_workers("cuda", None), 6)
            gpu.return_value = 90 * _GIB
            self.assertEqual(readahead_workers("cuda", None), 8)
            ram.return_value = 32 * _GIB
            self.assertEqual(readahead_workers("cuda", None), 4)
            ram.return_value = 16 * _GIB
            self.assertEqual(readahead_workers("cuda", None), 2)
            ram.return_value = 32 * _GIB
            gpu.return_value = 15 * _GIB
            cache = Mock()
            cache.used_gib.return_value = (180, 76)
            self.assertEqual(readahead_workers("cuda", cache), 8)
            # Cgroup CPU quota caps reader count even when host affinity lists 24 CPUs.
            quota.return_value = 7
            self.assertEqual(readahead_workers("cuda", cache), 3)
            quota.return_value = 6
            self.assertEqual(readahead_workers("cuda", cache), 2)
            cpus.return_value = {0, 1}
            self.assertEqual(readahead_workers("cuda", cache), 1)

    def test_device_cap_and_other_processes(self):
        with (patch("backend.memory._available_ram", return_value=11 * _GIB),
              patch("torch.cuda.mem_get_info", return_value=(93*_GIB, 96*_GIB)),
              patch("torch.cuda.memory_reserved", return_value=2*_GIB),
              patch("torch.cuda.memory_allocated", return_value=1*_GIB),
              patch("torch.cuda.get_per_process_memory_fraction", return_value=8/96, create=True)):
            plan = plan_clip(requested_limits(), 61_500, "cuda:0", WeightSession())
            self.assertEqual(plan, Swap(8, 256, True, True, 0, 0))

    def test_loaded_weights_count_once(self):
        from unittest.mock import Mock
        session = Mock()
        session.retained_gib.return_value = (180, 76)
        session.retained_budget.return_value = (180, 76)
        with (patch("backend.memory._available_ram", return_value=34 * _GIB),
              patch("backend.memory._cuda_headroom", return_value=20 * _GIB)):
            cfg = Swap(128, 4096, True, True, 180, 76)
            self.assertEqual(plan_clip(cfg, 27_500, "cuda:0", session), cfg)
            session.retained_gib.assert_called_once_with(torch.device("cuda:0"))

    def test_sub_gib_rounding_recovers_usable_consumer_cache(self):
        auto = requested_limits()
        self.assertGreaterEqual(activation_reserve(61_561), 4 + 61_561 * 128 / 1024**2)
        self.assertLess(activation_reserve(61_561), 12)
        self.assertGreaterEqual(activation_reserve(115_768), 4 + 115_768 * 128 / 1024**2)
        self.assertLess(activation_reserve(115_768), 19)

        # 16 GiB GPU / 32 GiB RAM at 720p: recovers +0.875 GiB RAM and +0.875 GiB VRAM vs int().
        p16 = fit_limits(auto, 61_561, 27.8, 15.6)
        self.assertEqual(p16.ram_cache_gb, 13.875)
        self.assertEqual(p16.vram_cache_gb, 3.875)
        self.assertLessEqual(p16.vram_cache_gb, 15.6 - activation_reserve(61_561))

        # 24 GiB GPU / 64 GiB RAM at 480p: recovers +0.75 GiB RAM and +0.75 GiB VRAM vs int().
        p24 = fit_limits(auto, 27_391, 58.8, 23.5)
        self.assertEqual(p24.ram_cache_gb, 32.75)
        self.assertEqual(p24.vram_cache_gb, 11.75)
        self.assertLessEqual(p24.vram_cache_gb, 23.5 / 2)

        # 32 GiB GPU / 64 GiB RAM at 480p: recovers +0.75 GiB RAM and +0.75 GiB VRAM vs int().
        p32 = fit_limits(auto, 27_391, 58.8, 31.5)
        self.assertEqual(p32.ram_cache_gb, 32.75)
        self.assertEqual(p32.vram_cache_gb, 15.75)
        self.assertLessEqual(p32.vram_cache_gb, 31.5 / 2)

        # 8 GiB & 12 GiB GPUs keep VRAM cache off while recovering fractional RAM cache.
        for cap in (7.8, 11.8):
            p_low = fit_limits(auto, 27_391, 27.8, cap)
            self.assertEqual(p_low.vram_cache_gb, 0)
            self.assertEqual(p_low.ram_cache_gb, 13.875)

    def _mock_retained_session(self, device, budget, used):
        from unittest.mock import Mock
        session = WeightSession()
        cache = Mock()
        cache.used_gib.return_value = used
        session._key = (budget, torch.device(device), None, ())
        session._packed = (cache, [])
        return session

    def test_plan_clip_canonicalizes_indexless_cuda_device(self):
        auto = requested_limits()
        session = self._mock_retained_session("cuda:0", (32.75, 11.5), (32.7, 11.45))
        with (patch("torch.cuda.current_device", return_value=0),
              patch("backend.memory._available_ram", return_value=int(26.1 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(12.125 * _GIB))):
            plan = plan_clip(auto, 27_391, "cuda", session)
        self.assertEqual((plan.ram_cache_gb, plan.vram_cache_gb), (32.75, 11.5))
        self.assertEqual((plan.experts_per_batch, plan.token_chunk), (32, 1024))

    def test_plan_clip_stabilizes_retained_cache_across_prompt_jitter(self):
        auto = requested_limits()
        session = self._mock_retained_session("cuda:0", (32.75, 11.5), (32.7, 11.45))
        # A little more available memory does not force a cache rebuild.
        for avail_ram, avail_vram in ((26.1, 12.1), (26.6, 12.3)):
            with self.subTest(avail_ram=avail_ram, avail_vram=avail_vram):
                with (patch("backend.memory._available_ram", return_value=int(avail_ram * _GIB)),
                      patch("backend.memory._cuda_headroom", return_value=int(avail_vram * _GIB))):
                    plan = plan_clip(auto, 27_450, "cuda:0", session)
                self.assertEqual((plan.ram_cache_gb, plan.vram_cache_gb), (32.75, 11.5))

        # 12 GiB GPU with RAM-only retained cache keeps RAM cache even when 720p shrinks batch size.
        ram_only = self._mock_retained_session("cuda:0", (13.875, 0), (13.8, 0))
        with (patch("backend.memory._available_ram", return_value=int(14.1 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(11.4 * _GIB))):
            plan_720 = plan_clip(auto, 115_768, "cuda:0", ram_only)
        self.assertEqual((plan_720.ram_cache_gb, plan_720.vram_cache_gb), (13.875, 0))
        self.assertEqual((plan_720.experts_per_batch, plan_720.token_chunk), (8, 256))

        # CPU session also counts its retained RAM cache.
        cpu_session = self._mock_retained_session("cpu", (13.875, 0), (13.8, 0))
        with patch("backend.memory._available_ram", return_value=int(14.1 * _GIB)):
            cpu_plan = plan_clip(auto, 27_391, "cpu", cpu_session)
        self.assertEqual(cpu_plan.ram_cache_gb, 13.875)

    def test_plan_clip_evicts_retained_cache_on_larger_clip_override_or_pressure(self):
        auto = requested_limits()
        session = self._mock_retained_session("cuda:0", (32.75, 11.5), (32.7, 11.45))

        # Even a small reduction in free memory must preserve the full decode reserve.
        with (patch("backend.memory._available_ram", return_value=int(25.6 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(11.75 * _GIB))):
            smaller = plan_clip(auto, 27_391, "cuda:0", session)
        self.assertLessEqual(smaller.vram_cache_gb, 11.75 + 11.45 - 12)
        self.assertLessEqual(smaller.ram_cache_gb, 25.6 + 32.7 - 26)

        # Switching 480p -> 720p requires more activation VRAM; must drop oversized VRAM cache.
        with (patch("backend.memory._available_ram", return_value=int(26.1 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(12.05 * _GIB))):
            plan_720 = plan_clip(auto, 61_561, "cuda:0", session)
        self.assertLess(plan_720.vram_cache_gb, 11.5)
        self.assertLessEqual(plan_720.vram_cache_gb, 23.5 - activation_reserve(61_561) - 4)

        # Switching 720p -> 480p frees >= 2 GiB VRAM capacity; rebuilds to claim larger VRAM cache.
        small_vram = self._mock_retained_session("cuda:0", (32.75, 7.875), (32.7, 7.75))
        with (patch("backend.memory._available_ram", return_value=int(26.1 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(15.75 * _GIB))):
            plan_480 = plan_clip(auto, 27_391, "cuda:0", small_vram)
        self.assertEqual(plan_480.vram_cache_gb, 11.5)

        # User overrides always win over retained budgets.
        capped = requested_limits(ram=16, vram=0)
        with (patch("backend.memory._available_ram", return_value=int(26.1 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(12.05 * _GIB))):
            plan_cap = plan_clip(capped, 27_391, "cuda:0", session)
        self.assertEqual((plan_cap.ram_cache_gb, plan_cap.vram_cache_gb), (16, 0))

        # External RAM/VRAM pressure refuses reuse and lowers cache budgets safely.
        with (patch("backend.memory._available_ram", return_value=int(8.0 * _GIB)),
              patch("backend.memory._cuda_headroom", return_value=int(7.0 * _GIB))):
            plan_tight = plan_clip(auto, 27_391, "cuda:0", session)
        self.assertLess(plan_tight.ram_cache_gb, 32.75)
        self.assertLess(plan_tight.vram_cache_gb, 11.5)
