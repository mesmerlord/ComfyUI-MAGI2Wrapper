"""CPU-only tests for MAGI-2 multi-GPU planning, import hygiene, distributed parity, and worker lifecycle.

Run strictly on CPU with CUDA_VISIBLE_DEVICES="" — never touches local GPUs.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import magi2 as m
from backend.magi2_config import ModelConfig, MoEConfig
from backend.memory import requested_limits
from backend.nvfp4_int8 import can_use_nvfp4_native
from backend.parallel_plan import (
    GPUInfo,
    ParallelConfig,
    ParallelPlan,
    is_consumer_geforce,
    parse_gpu_ids,
    plan_parallel,
)
from backend.parallel_runner import ParallelSession, ParallelWorkerPool, run_parallel_sample
from backend.sampler import lengths
from backend.sharded_weights import detect_checkpoint_format
from backend.stream import StreamingTransformer
from backend.weights import Swap, _GIB

GIB = _GIB


def _gpu(idx: int, name: str, cap: tuple[int, int], total_gib: float, free_gib: float | None = None) -> GPUInfo:
    return GPUInfo(idx, name, cap, total_gib, total_gib - 0.8 if free_gib is None else free_gib)


def _tiny_cfg(num_heads_kv: int = 8, num_heads_moe: int = 8) -> ModelConfig:
    """Small valid MAGI-2 config supporting W in {1, 2, 4, 8} and 256-wide ConvRot blocks."""
    return ModelConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=32,
        num_heads_q=8,
        num_heads_kv=num_heads_kv,
        text_in_channels=32,
        intermediate_size=256,
        mm_layers=[0],
        moe_config=MoEConfig(
            num_experts=4,
            top_k=2,
            route_scale=1.0,
            num_heads=num_heads_moe,
            moe_layers=[1],
            expert_intermediate_size=256,
            shared_expert_intermediate_size=256,
            modality_specific_expert_intermediate_size=256,
            split_merge_intermediate_size=256 * num_heads_moe,
        ),
    )


def _build_synthetic_checkpoint(root: Path, cfg: ModelConfig, fmt: str) -> list[Path]:
    """Build a complete synthetic 2-layer MAGI-2 checkpoint in nvfp4 or int8_tensorwise format."""
    torch.manual_seed(1234 if fmt == "nvfp4" else 5678)
    with torch.device("meta"):
        model = m.Magi2Transformer(cfg)

    index: dict[str, str] = {}
    files: list[Path] = []

    def _pack_layer(state_keys: dict[str, torch.Tensor], is_adapter: bool) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for full, param in state_keys.items():
            shape = tuple(param.shape)
            if is_adapter or param.dtype == torch.float32:
                if "norm" in full:
                    out[full] = torch.ones(shape, dtype=param.dtype)
                elif "router.weight" in full:
                    out[full] = torch.randn(shape, dtype=param.dtype) * 0.5
                elif "router.expert_bias" in full:
                    out[full] = torch.linspace(-0.4, 0.4, shape[0], dtype=param.dtype)
                else:
                    out[full] = torch.randn(shape, dtype=param.dtype) * 0.03
                continue
            prefix = full.removesuffix(".weight")
            out_shape, k = shape[:-1], shape[-1]
            scale = 1.0 / math.sqrt(k)
            spec = dict(format=fmt, convrot_groupsize=256)
            if param.ndim == 3:
                spec["num_experts"] = out_shape[0]
            out[prefix + ".comfy_quant"] = torch.tensor(list(json.dumps(spec).encode()), dtype=torch.uint8)
            raw = torch.randint(0, 256, (*out_shape, k if fmt == "int8_tensorwise" else k // 2), dtype=torch.uint8)
            out[prefix + ".weight"] = raw if fmt == "nvfp4" else raw.view(torch.int8)
            if fmt == "int8_tensorwise":
                out[prefix + ".weight_scale"] = torch.full((*out_shape, 1), scale / 80.0, dtype=torch.float32)
            elif fmt == "nvfp4":
                out[prefix + ".weight_scale"] = torch.ones((*out_shape, k // 16)).to(torch.float8_e4m3fn)
                out[prefix + ".weight_scale_2"] = torch.full(
                    (out_shape[0] if len(out_shape) > 1 else 1,), scale / 3.5, dtype=torch.float32
                )
        return out

    all_sd = model.state_dict()
    for i in range(-1, cfg.num_layers):
        prefix_match = ("pre_adapter.", "post_adapter.") if i == -1 else (f"block.layers.{i}.",)
        subset = {k: v for k, v in all_sd.items() if k.startswith(prefix_match)}
        packed = _pack_layer(subset, is_adapter=(i == -1))
        fname = f"weights-{i + 1}.safetensors"
        fpath = root / fname
        save_file(packed, fpath)
        files.append(fpath)
        for k in packed:
            index[k] = fname

    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    save_file({"mean": torch.zeros(64), "std": torch.ones(64)}, root / "audio_latent_stats.safetensors")
    return files


class ImportHygieneTests(unittest.TestCase):
    def test_importing_wrapper_and_all_parallel_modules_never_initializes_cuda(self):
        code = """
import sys, torch
sys.path.insert(0, %r)

def _boom(*a, **kw):
    raise AssertionError("CUDA probing called eagerly at import time!")

# Guard CUDA discovery APIs before importing wrapper modules
orig_init = torch.cuda.is_initialized
torch.cuda.device_count = _boom
torch.cuda.get_device_capability = _boom
torch.cuda.get_device_properties = _boom
torch.cuda.mem_get_info = _boom

import nodes
from backend import (
    dist_parallel,
    dist_stream,
    fast_attention,
    fast_grouped,
    fast_ops,
    nvfp4_int8,
    parallel,
    parallel_plan,
    parallel_runner,
    sharded_weights,
    swiglu535,
)

assert not orig_init(), "CUDA was initialized during module import!"
assert "MAGI2MultiGPU" in nodes.NODE_CLASS_MAPPINGS
print("IMPORT_HYGIENE_OK")
""" % str(ROOT)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertIn("IMPORT_HYGIENE_OK", res.stdout)


class PlannerAndFallbackTests(unittest.TestCase):
    def _caps(self, *, nccl=True, triton=True, fp8=True, fp16=True):
        return {"nccl": nccl, "triton": triton, "sage_fp8_cuda": fp8, "sage_fp16_cuda": fp16}

    def test_valid_world_sizes_and_odd_gpu_count_normalization(self):
        swap = requested_limits()
        for count, expected_w, expect_warn in (
            (1, 1, False),
            (2, 2, False),
            (3, 2, True),
            (4, 4, False),
            (6, 4, True),
            (8, 8, False),
            (10, 8, True),
        ):
            with self.subTest(count=count):
                gpus = [_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(count)]
                plan = plan_parallel(
                    ParallelConfig(gpus="auto", speed_mode="fast"),
                    swap,
                    61_500,
                    ckpt_bytes=int(253.6 * GIB),
                    ckpt_format="nvfp4",
                    gpus=gpus,
                    avail_ram_bytes=int(504 * GIB),
                    caps=self._caps(),
                    platform_name="linux",
                )
                self.assertEqual(plan.world_size, expected_w)
                self.assertEqual(len(plan.gpu_ids), expected_w)
                has_count_warn = any("divisors of its 8 attention KV heads" in w for w in plan.warnings)
                self.assertEqual(has_count_warn, expect_warn)

        # Requesting 4 GPUs on a 2-GPU box steps down to 2 with a clear warning.
        gpus2 = [_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(2)]
        step_down = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            61_500,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=gpus2,
            avail_ram_bytes=int(300 * GIB),
            caps=self._caps(),
            platform_name="linux",
        )
        self.assertEqual(step_down.world_size, 2)
        self.assertTrue(any("stepping down to 2" in w for w in step_down.warnings))

    def test_windows_and_missing_nccl_fallback_to_single_gpu(self):
        swap = requested_limits()
        gpus4 = [_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(4)]

        win_plan = plan_parallel(
            ParallelConfig(gpus="auto", speed_mode="fast"),
            swap,
            27_500,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=gpus4,
            avail_ram_bytes=int(300 * GIB),
            caps=self._caps(nccl=False),
            platform_name="win32",
        )
        self.assertEqual(win_plan.world_size, 1)
        self.assertEqual(win_plan.dist_backend, "none")
        self.assertTrue(any("Windows" in w and "1-GPU" in w for w in win_plan.warnings))

        no_nccl = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            27_500,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=gpus4,
            avail_ram_bytes=int(300 * GIB),
            caps=self._caps(nccl=False),
            platform_name="linux",
        )
        self.assertEqual(no_nccl.world_size, 1)
        self.assertTrue(any("NCCL" in w and "1-GPU" in w for w in no_nccl.warnings))

    def test_heterogeneous_gpus_and_pre_ampere_exclusion(self):
        swap = requested_limits()
        # 1 pre-Ampere Turing GPU + 2 heterogeneous Ampere/Ada GPUs -> skips Turing, uses 2 GPUs capped at 3090 sm_86.
        gpus = [
            _gpu(0, "NVIDIA GeForce RTX 2080 Ti", (7, 5), 11.0),
            _gpu(1, "NVIDIA GeForce RTX 5090", (12, 0), 32.0, free_gib=31.0),
            _gpu(2, "NVIDIA GeForce RTX 3090", (8, 6), 24.0, free_gib=23.0),
        ]
        plan = plan_parallel(
            ParallelConfig(gpus="auto", speed_mode="fast"),
            swap,
            61_500,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=gpus,
            avail_ram_bytes=int(300 * GIB),
            caps=self._caps(),
            platform_name="linux",
        )
        self.assertEqual(plan.world_size, 2)
        self.assertEqual(plan.gpu_ids, (1, 2))
        self.assertTrue(any("RTX 2080 Ti" in w and "Ampere" in w for w in plan.warnings))
        self.assertTrue(any("Heterogeneous GPUs" in w for w in plan.warnings))
        # Lowest compute capability is sm_86 -> MUST NOT pick sage_cuda_fp8!
        self.assertEqual(plan.attn_backend, "sage_cuda")
        self.assertLessEqual(plan.vram_cache_gb, 23.0 - plan.vram_reserve_gb)

    def test_architecture_kernel_selection_sm86_sm89_sm120_sm103_and_lossless(self):
        swap = requested_limits()

        # sm_86 (RTX 3090): avoids sage_cuda_fp8 -> picks sage_cuda (or sage_triton if no sageattention)
        p30 = plan_parallel(
            ParallelConfig(gpus="2", speed_mode="fast"),
            swap,
            61_500,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=[_gpu(i, "NVIDIA GeForce RTX 3090", (8, 6), 24.0) for i in range(2)],
            avail_ram_bytes=int(300 * GIB),
            caps=self._caps(fp8=True, fp16=True),
            platform_name="linux",
        )
        self.assertEqual(p30.attn_backend, "sage_cuda")
        self.assertEqual(p30.gemm_backend, "int8_w8a8")
        self.assertEqual(p30.quant_comm, "int8")

        # sm_89 (RTX 4090): picks sage_cuda_fp8 + int8_w8a8; falls back to sage_triton without sageattention
        p40 = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            100_649,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=[_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(4)],
            avail_ram_bytes=int(252 * GIB),
            caps=self._caps(fp8=True, fp16=True),
            platform_name="linux",
        )
        self.assertEqual(p40.attn_backend, "sage_cuda_fp8")
        self.assertEqual(p40.gemm_backend, "int8_w8a8")
        self.assertEqual(p40.quant_comm, "int8")
        self.assertFalse(p40.partial_fit)

        p40_nosage = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            100_649,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=[_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(4)],
            avail_ram_bytes=int(252 * GIB),
            caps=self._caps(fp8=False, fp16=False, triton=True),
            platform_name="linux",
        )
        self.assertEqual(p40_nosage.attn_backend, "sage_triton")

        # sm_120 (RTX 5090): picks sage_cuda_fp8 + int8_w8a8 (native FP4 hook safely disabled by default)
        self.assertFalse(can_use_nvfp4_native((12, 0)))
        p50 = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            100_649,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=[_gpu(i, "NVIDIA GeForce RTX 5090", (12, 0), 32.0) for i in range(4)],
            avail_ram_bytes=int(280 * GIB),
            caps=self._caps(fp8=True, fp16=True),
            platform_name="linux",
        )
        self.assertEqual(p50.attn_backend, "sage_cuda_fp8")
        self.assertEqual(p50.gemm_backend, "int8_w8a8")
        self.assertTrue(any("sm_120" in n for n in p50.notes))

        # sm_103 (Blackwell Ultra / B300): MUST avoid int8_w8a8 AND INT8-QK SageAttention!
        pb300 = plan_parallel(
            ParallelConfig(gpus="2", speed_mode="fast"),
            swap,
            100_649,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=[_gpu(i, "NVIDIA B300", (10, 3), 268.0) for i in range(2)],
            avail_ram_bytes=int(500 * GIB),
            caps=self._caps(fp8=True, fp16=True),
            platform_name="linux",
        )
        self.assertEqual(pb300.attn_backend, "fa2")
        self.assertEqual(pb300.gemm_backend, "cublas")
        self.assertEqual(pb300.quant_comm, "none")
        self.assertTrue(any("sm_103" in w for w in pb300.warnings))

        # Lossless mode keeps pure BF16 FA2 + triton_v2 + quant_comm="none"
        p_loss = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="lossless"),
            swap,
            61_500,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=[_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(4)],
            avail_ram_bytes=int(252 * GIB),
            caps=self._caps(),
            platform_name="linux",
        )
        self.assertEqual(p_loss.attn_backend, "fa2")
        self.assertEqual(p_loss.gemm_backend, "triton_v2")
        self.assertEqual(p_loss.quant_comm, "none")
        self.assertFalse(p_loss.use_fused_ops)

    def test_nccl_p2p_disable_only_on_8x_geforce(self):
        swap = requested_limits()
        self.assertTrue(is_consumer_geforce("NVIDIA GeForce RTX 4090"))
        self.assertTrue(is_consumer_geforce("NVIDIA GeForce RTX 5090"))
        self.assertTrue(is_consumer_geforce("NVIDIA RTX 5080"))
        self.assertFalse(is_consumer_geforce("NVIDIA RTX PRO 6000 Blackwell Workstation Edition"))
        self.assertFalse(is_consumer_geforce("NVIDIA H200 SXM"))
        self.assertFalse(is_consumer_geforce("NVIDIA B200"))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NCCL_P2P_DISABLE", None)
            # 8x GeForce -> NCCL_P2P_DISABLE=1 automatically!
            p8_geforce = plan_parallel(
                ParallelConfig(gpus="8", speed_mode="fast"),
                swap,
                100_649,
                ckpt_bytes=int(253.6 * GIB),
                ckpt_format="nvfp4",
                gpus=[_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(8)],
                avail_ram_bytes=int(504 * GIB),
                caps=self._caps(),
                platform_name="linux",
            )
            self.assertEqual(p8_geforce.nccl_env.get("NCCL_P2P_DISABLE"), "1")
            self.assertEqual(p8_geforce.nccl_env.get("NCCL_IB_DISABLE"), "1")
            self.assertEqual(p8_geforce.nccl_env.get("NCCL_CUMEM_ENABLE"), "0")

            # 4x GeForce -> native P2P preserved!
            p4_geforce = plan_parallel(
                ParallelConfig(gpus="4", speed_mode="fast"),
                swap,
                100_649,
                ckpt_bytes=int(253.6 * GIB),
                ckpt_format="nvfp4",
                gpus=[_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(4)],
                avail_ram_bytes=int(252 * GIB),
                caps=self._caps(),
                platform_name="linux",
            )
            self.assertNotIn("NCCL_P2P_DISABLE", p4_geforce.nccl_env)

            # 8x Workstation / Datacenter (RTX PRO 6000 / H200) -> native P2P preserved!
            p8_pro = plan_parallel(
                ParallelConfig(gpus="8", speed_mode="fast"),
                swap,
                100_649,
                ckpt_bytes=int(452.5 * GIB),
                ckpt_format="int8_tensorwise",
                gpus=[_gpu(i, "NVIDIA RTX PRO 6000 Blackwell", (12, 0), 96.0) for i in range(8)],
                avail_ram_bytes=int(504 * GIB),
                caps=self._caps(),
                platform_name="linux",
            )
            self.assertNotIn("NCCL_P2P_DISABLE", p8_pro.nccl_env)

            # 2x B200 (NVLink) -> quant_comm="none" even in fast mode!
            p2_b200 = plan_parallel(
                ParallelConfig(gpus="2", speed_mode="fast"),
                swap,
                100_649,
                ckpt_bytes=int(253.6 * GIB),
                ckpt_format="nvfp4",
                gpus=[_gpu(i, "NVIDIA B200", (10, 0), 179.0) for i in range(2)],
                avail_ram_bytes=int(400 * GIB),
                caps=self._caps(),
                platform_name="linux",
            )
            self.assertEqual(p2_b200.quant_comm, "none")
            self.assertEqual(p2_b200.pinned_ram_gb, 0.0)
            self.assertEqual(p2_b200.ram_cache_gb, 0.0)

    def test_low_ram_partial_fit_warning_and_low_vram_fallback(self):
        swap = requested_limits()
        gpus4 = [_gpu(i, "NVIDIA GeForce RTX 4090", (8, 9), 24.0) for i in range(4)]

        # 452.5 GiB INT8-ConvRot on 4x 4090 + 252 GiB RAM -> partial fit warning + NVFP4 tip!
        partial = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            100_649,
            ckpt_bytes=int(452.5 * GIB),
            ckpt_format="int8_tensorwise",
            gpus=gpus4,
            avail_ram_bytes=int(252 * GIB),
            caps=self._caps(),
            platform_name="linux",
        )
        self.assertTrue(partial.partial_fit)
        self.assertEqual(partial.world_size, 4)
        self.assertGreater(partial.vram_cache_gb, 0)
        self.assertGreater(partial.pinned_ram_gb + partial.ram_cache_gb, 0)
        warn_text = "\n".join(partial.warnings)
        self.assertIn("INT8-ConvRot", warn_text)
        self.assertIn("452.5 GiB", warn_text)
        self.assertIn("sharded SSD streaming", warn_text)
        self.assertIn("MAGI-2-NVFP4", warn_text)

        # Tiny VRAM (< multi-GPU activation floor) -> auto fallback to 1-GPU streaming!
        tight_gpus = [_gpu(i, "NVIDIA GeForce RTX 3060", (8, 6), 6.0, free_gib=5.2) for i in range(2)]
        tight = plan_parallel(
            ParallelConfig(gpus="2", speed_mode="fast"),
            swap,
            115_000,
            ckpt_bytes=int(253.6 * GIB),
            ckpt_format="nvfp4",
            gpus=tight_gpus,
            avail_ram_bytes=int(64 * GIB),
            caps=self._caps(),
            platform_name="linux",
        )
        self.assertEqual(tight.world_size, 1)
        self.assertTrue(any("1-GPU low-VRAM streaming" in w for w in tight.warnings))

    def test_gpu_ids_parsing_and_node_validation(self):
        import nodes

        self.assertIsNone(parse_gpu_ids(""))
        self.assertEqual(parse_gpu_ids("2, 0, 2, 1"), [2, 0, 1])
        with self.assertRaises(ValueError):
            parse_gpu_ids("0,foo")
        with self.assertRaises(ValueError):
            parse_gpu_ids("-1")

        self.assertIs(nodes.MAGI2MultiGPU.VALIDATE_INPUTS("auto", "fast", "0,1"), True)
        self.assertIn("Invalid", nodes.MAGI2MultiGPU.VALIDATE_INPUTS("auto", "fast", "x,y"))
        self.assertIn("Choose", nodes.MAGI2MultiGPU.VALIDATE_INPUTS("3", "fast", ""))

    def test_run_parallel_sample_delegates_gracefully_on_single_gpu_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "w0.safetensors"
            shard.write_bytes(b"0" * 16)
            plan = ParallelPlan(
                world_size=1,
                gpu_ids=(),
                dist_backend="none",
                use_v2_single_gpu=False,
                attn_backend="fa2",
                gemm_backend="cublas",
                quant_comm="none",
                use_fused_ops=False,
                swap=Swap(8, 256, False, False, 0, 0),
                vram_cache_gb=0.0,
                pinned_ram_gb=0.0,
                ram_cache_gb=0.0,
                vram_reserve_gb=8.0,
                moe_only_host=False,
                partial_fit=False,
                ckpt_format="nvfp4",
                ckpt_gib=0.0,
                effective_usable_gib=16.0,
                warnings=("Simulated fallback warning",),
            )
            dummy = (torch.zeros(48, 1, 2, 2), torch.zeros(1, 64))
            with (patch("backend.sampler.sample", return_value=dummy) as legacy_fn,
                  patch("backend.memory.plan_clip", return_value=plan.swap),
                  patch("backend.parallel_runner.detect_checkpoint_format", return_value="nvfp4")):
                v, a = run_parallel_sample(
                    root, plan.swap, ParallelConfig(gpus="auto", speed_mode="fast"),
                    torch.zeros(2, 5120), 64, 64, 0.2, 12.5, 1, 42,
                    files=[shard], plan_override=plan,
                )
            legacy_fn.assert_called_once()
            self.assertEqual(v.shape, dummy[0].shape)
            self.assertEqual(a.shape, dummy[1].shape)


class DistributedGlooParityAndLifecycleTests(unittest.TestCase):
    def _make_cpu_plan(self, ws: int, ckpt_format: str, *, quant_comm: str = "none", ram_gb: float = 0.5) -> ParallelPlan:
        return ParallelPlan(
            world_size=ws,
            gpu_ids=(),
            dist_backend="gloo",
            use_v2_single_gpu=False,
            attn_backend="fa2",
            gemm_backend="cublas",
            quant_comm=quant_comm,
            use_fused_ops=False,
            swap=Swap(2, 16, False, False, ram_cache_gb=ram_gb, vram_cache_gb=0.0),
            vram_cache_gb=0.0,
            pinned_ram_gb=0.0,
            ram_cache_gb=ram_gb,
            vram_reserve_gb=0.0,
            moe_only_host=False,
            partial_fit=False,
            ckpt_format=ckpt_format,
            ckpt_gib=0.05,
            effective_usable_gib=16.0,
        )

    @torch.inference_mode()
    def _run_w1_reference(self, root: Path, files: list[Path], cfg: ModelConfig, text: torch.Tensor,
                          width: int, height: int, seconds: float, fps: float, steps: int, seed: int):
        from backend.data_proxy import References, Sequence
        from backend.sampler import _noise
        from backend.stream import config as load_full_cfg

        t, a = lengths(seconds, fps)
        grid = (t, height // 16, width // 16)
        ec = load_full_cfg().evaluation_config
        video = _noise((48, *grid), seed, "base_video", "cpu")
        audio = _noise((a, 64), seed, "base_audio", "cpu")
        seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                       text=text, refs=References(), device=torch.device("cpu"))
        schedule = torch.linspace(1.0, 0.0, steps + 1)
        vt = ec.shift * schedule / (1 + (ec.shift - 1) * schedule)
        at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1) * schedule)
        model = StreamingTransformer(root, Swap(2, 16, False, False, 0, 0), "cpu",
                                     lambda: None, lambda: None, cfg, files=files)
        try:
            for i in range(steps):
                v, u = seq.forward(model, video, vt[i].repeat(t), audio, float(at[i]))
                video.sub_(v * (vt[i] - vt[i + 1]))
                audio.sub_(u * (at[i] - at[i + 1]))
            return video, audio
        finally:
            model.close()

    def test_gloo_multiprocess_parity_nvfp4_and_int8_convrot(self):
        """Real multi-process Gloo parity across W=2 and W=4 (and W=8 for NVFP4) vs W=1 reference."""
        cfg = _tiny_cfg(num_heads_kv=8, num_heads_moe=8)
        torch.manual_seed(42)
        text = torch.randn(5, cfg.text_in_channels)
        width, height, seconds, fps, steps, seed = 32, 32, 0.2, 12.5, 2, 19

        for fmt, world_sizes in (("nvfp4", (2, 4, 8)), ("int8_tensorwise", (2, 4))):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                files = _build_synthetic_checkpoint(root, cfg, fmt)
                self.assertEqual(detect_checkpoint_format(files), fmt)

                ref_v, ref_a = self._run_w1_reference(root, files, cfg, text, width, height, seconds, fps, steps, seed)

                for ws in world_sizes:
                    with self.subTest(fmt=fmt, world_size=ws):
                        plan = self._make_cpu_plan(ws, fmt, quant_comm="none")
                        progress_events: list[tuple[int, int]] = []
                        pool = ParallelWorkerPool(ws, (), dist_backend="gloo")
                        try:
                            pool.start()
                            got_v, got_a, stats = pool.run_sample(
                                root=root,
                                files=files,
                                swap=plan.swap,
                                text=text,
                                width=width,
                                height=height,
                                seconds=seconds,
                                fps=fps,
                                steps=steps,
                                seed=seed,
                                plan=plan,
                                arch_cfg=cfg,
                                keep_cache=False,
                                progress=lambda done, total: progress_events.append((done, total)),
                            )
                        finally:
                            pool.close()

                        self.assertEqual(stats["world_size"], ws)
                        self.assertEqual(got_v.shape, ref_v.shape)
                        self.assertEqual(got_a.shape, ref_a.shape)
                        self.assertTrue(torch.isfinite(got_v).all() and torch.isfinite(got_a).all())
                        cos_v = float(F.cosine_similarity(ref_v.double().reshape(1, -1), got_v.double().reshape(1, -1)).item())
                        cos_a = float(F.cosine_similarity(ref_a.double().reshape(1, -1), got_a.double().reshape(1, -1)).item())
                        self.assertGreaterEqual(cos_v, 0.99999, f"{fmt} W={ws} video cos={cos_v}")
                        self.assertGreaterEqual(cos_a, 0.99999, f"{fmt} W={ws} audio cos={cos_a}")
                        # Verify monotonic per-layer progress relay (2 steps * 2 layers = 4 ticks)
                        self.assertEqual(progress_events, [(1, 4), (2, 4), (3, 4), (4, 4)])

                # Also verify INT8 communication compression path on CPU Gloo W=2
                with self.subTest(fmt=fmt, quant_comm="int8"):
                    plan_q = self._make_cpu_plan(2, fmt, quant_comm="int8")
                    pool = ParallelWorkerPool(2, (), dist_backend="gloo")
                    try:
                        pool.start()
                        got_v, got_a, _ = pool.run_sample(
                            root=root, files=files, swap=plan_q.swap, text=text,
                            width=width, height=height, seconds=seconds, fps=fps, steps=1, seed=seed,
                            plan=plan_q, arch_cfg=cfg,
                        )
                    finally:
                        pool.close()
                    self.assertTrue(torch.isfinite(got_v).all() and torch.isfinite(got_a).all())

    def test_warm_session_reuse_and_clean_cancellation_no_orphans(self):
        cfg = _tiny_cfg(num_heads_kv=4, num_heads_moe=4)
        torch.manual_seed(99)
        text = torch.randn(3, cfg.text_in_channels)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = _build_synthetic_checkpoint(root, cfg, "nvfp4")
            plan = self._make_cpu_plan(2, "nvfp4", ram_gb=0.5)

            # 1. Warm multi-clip session reuse: same worker PIDs survive across clips, then exit cleanly on close()
            session = ParallelSession()
            try:
                pool = session.acquire_pool(plan)
                pids_clip1 = [p.pid for p in pool._procs]
                self.assertTrue(pool.alive)
                v1, a1, stats1 = pool.run_sample(
                    root=root, files=files, swap=plan.swap, text=text,
                    width=32, height=32, seconds=0.2, fps=12.5, steps=1, seed=1,
                    plan=plan, arch_cfg=cfg, keep_cache=True,
                )
                session.record_usage(stats1)
                self.assertTrue(pool.alive)

                pool2 = session.acquire_pool(plan)
                self.assertIs(pool2, pool)
                self.assertEqual([p.pid for p in pool2._procs], pids_clip1)
                v2, a2, _ = pool2.run_sample(
                    root=root, files=files, swap=plan.swap, text=text,
                    width=32, height=32, seconds=0.2, fps=12.5, steps=1, seed=2,
                    plan=plan, arch_cfg=cfg, keep_cache=True,
                )
                self.assertFalse(torch.equal(v1, v2))
                self.assertTrue(torch.isfinite(a1).all() and torch.isfinite(a2).all())
                procs_ref = list(pool._procs)
            finally:
                session.close()
            self.assertTrue(all(p.poll() is not None for p in procs_ref), "Worker process leaked after session.close()!")

            # 2. Mid-run cancellation via ComfyUI interrupt leaves ZERO orphan workers
            pool = ParallelWorkerPool(2, (), dist_backend="gloo")
            pool.start()
            procs_ref = list(pool._procs)
            ticks = 0

            def cancel_soon():
                nonlocal ticks
                ticks += 1
                if ticks >= 2:
                    raise InterruptedError("Simulated ComfyUI Cancel")

            with self.assertRaises(InterruptedError):
                pool.run_sample(
                    root=root, files=files, swap=plan.swap, text=text,
                    width=32, height=32, seconds=0.2, fps=12.5, steps=4, seed=7,
                    plan=plan, arch_cfg=cfg, interrupt=cancel_soon,
                )
            self.assertFalse(pool.alive)
            self.assertTrue(all(p.poll() is not None for p in procs_ref), "Orphan worker process left after cancel!")

    def test_comfyui_nodes_unload_models_before_multi_gpu_and_keep_single_gpu_compat(self):
        import importlib.util
        import types

        # Load nodes.py as a package (matching ComfyUI's custom-node loader) with mocked comfy modules.
        fake_mm = types.SimpleNamespace(
            throw_exception_if_processing_interrupted=Mock(),
            unload_all_models=Mock(),
            soft_empty_cache=Mock(),
            get_torch_device=Mock(return_value=torch.device("cpu")),
            free_memory=Mock(),
        )
        fake_bar_cls = Mock()
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.model_management = fake_mm
        fake_utils = types.ModuleType("comfy.utils")
        fake_utils.ProgressBar = fake_bar_cls
        fake_fp = types.ModuleType("folder_paths")
        fake_fp.models_dir = ""
        fake_fp.get_folder_paths = Mock(side_effect=KeyError)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            magi = root / "magi2"
            ckpt = magi / "MAGI-2-NVFP4"
            ckpt.mkdir(parents=True)
            (ckpt / "audio_latent_stats.safetensors").touch()
            (ckpt / "model.safetensors.index.json").touch()
            fake_fp.models_dir = str(root)

            with patch.dict(sys.modules, {
                "comfy": fake_comfy,
                "comfy.model_management": fake_mm,
                "comfy.utils": fake_utils,
                "folder_paths": fake_fp,
            }):
                spec = importlib.util.spec_from_file_location(
                    "_magi2_mgpu_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
                )
                pkg = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = pkg
                try:
                    spec.loader.exec_module(pkg)
                    loader = pkg.nodes.MAGI2ModelLoader()
                    mgpu = pkg.nodes.MAGI2MultiGPU()
                    sampler_node = pkg.nodes.MAGI2Sampler()

                    parallel_cfg, = mgpu.settings("auto", "fast", "")
                    with patch(f"{spec.name}.backend.weights.inspect_checkpoint", return_value=[ckpt / "s0"]):
                        loaded_1gpu, = loader.load(ckpt.name)
                        self.assertEqual(len(loaded_1gpu), 3)
                        loaded_mgpu, = loader.load(ckpt.name, keep_cache=True, parallel=parallel_cfg)
                        self.assertEqual(len(loaded_mgpu), 5)
                        self.assertIsNotNone(loaded_mgpu[3])
                        self.assertIs(loaded_mgpu[4], parallel_cfg)
                        loaded_mgpu[3].close()

                    dummy_out = (torch.zeros(48, 1, 2, 2), torch.zeros(1, 64))
                    with patch(f"{spec.name}.backend.parallel_runner.run_parallel_sample", return_value=dummy_out) as run_fn:
                        out, = sampler_node.run(
                            loaded_mgpu, torch.randn(4, 5120), 64, 64, 0.2, 12.5, 1, 42
                        )
                    fake_mm.unload_all_models.assert_called_once()
                    fake_mm.soft_empty_cache.assert_called_once()
                    run_fn.assert_called_once()
                    self.assertEqual(len(out), 4)
                finally:
                    for key in [k for k in sys.modules if k == spec.name or k.startswith(spec.name + ".")]:
                        sys.modules.pop(key, None)


if __name__ == "__main__":
    unittest.main()
