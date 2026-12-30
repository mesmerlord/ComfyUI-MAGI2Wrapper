"""CPU-only unit and parity tests for MAGI-2 SwiGLU-535 and multi-GPU optimizations.

Covers:
  1. Lazy import hygiene (never initializes CUDA).
  2. `swiglu_53_convrot` and `lm5_bp_convrot` pack/unpack parity, `is_shared_part`,
     `_slice_bank`, `Matrix`, `ShardedMatrix`, `detect_checkpoint_format`, `rank_uncached_file_ranges`.
  3. Radix-4 ConvRot-256 butterfly reference parity and `swiglu535.py` helpers.
  4. Direct multi-threaded `pread` Step-1 caching parity in `sharded_weights.py` (CPU).
  5. End-to-end SwiGLU-535 forward parity: `StreamingTransformer` vs `DistStreamingTransformer` (W=1 & Gloo W=2).
  6. `parallel_plan` + `DistContext.seq_to_head_async` (INT8 vs lossless pure BF16) +
     `fast_attention` zero-sync FP32 `SageFP8` & 2-tier nonfinite retry dispatch.
  7. `dense_overlay` cleanly skipping already-INT8/BF16-dense SwiGLU-535 checkpoints with no false warning.
  8. `download.py --format swiglu535 --dry-run` and `--upgrade-dense-int8` guard.

Run strictly on CPU with CUDA_VISIBLE_DEVICES="" — never touches local GPUs.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import download
from backend import fast_attention, magi2 as m, swiglu535, unpack as unpack_mod
from backend.dense_overlay import (
    OVERLAY_FILENAME,
    _quant_base_of_key,
    find_existing_overlay,
    is_dense_protected,
    resolve_dense_overlay,
)
from backend.dist_parallel import DistContext
from backend.fast_grouped import FastGroups
from backend.magi2_config import ModelConfig, MoEConfig
from backend.memory import requested_limits
from backend.parallel_plan import GPUInfo, ParallelConfig, ParallelPlan, plan_parallel
from backend.parallel_runner import ParallelWorkerPool
from backend.sampler import lengths
from backend.sharded_weights import (
    ShardedHostCache,
    ShardedMatrix,
    detect_checkpoint_format,
    rank_uncached_file_ranges,
)
from backend.stream import StreamingTransformer, _slice_bank
from backend.weights import Matrix, Swap, _GIB, is_shared_part, rotate, unpack


def _tiny_swiglu535_cfg(num_heads_kv: int = 8, num_heads_moe: int = 4) -> ModelConfig:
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


def _meta_u8(spec: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(spec, separators=(",", ":")).encode("utf-8")), dtype=torch.uint8)


def _build_synthetic_swiglu535_checkpoint(root: Path, cfg: ModelConfig) -> list[Path]:
    """Build a synthetic 2-layer SwiGLU-535 checkpoint matching real layout:
      - Shard 0: pre_adapter / post_adapter (verbatim FP32)
      - Shard 1 (Layer 0): verbatim BF16 (boundary MM layer)
      - Shard 2 (Layer 1): INT8-ConvRot dense projections + swiglu_53_convrot W_gate_up + lm5_bp_convrot W_down
    """
    torch.manual_seed(2026)
    model = m.Magi2Transformer(cfg).eval()
    for name, p in model.named_parameters():
        if "norm" in name:
            torch.nn.init.ones_(p)
        elif "router.weight" in name:
            torch.nn.init.normal_(p, 0.0, 0.5)
        elif "router.expert_bias" in name:
            p.data.copy_(torch.linspace(-0.4, 0.4, p.shape[0], dtype=p.dtype))
        else:
            torch.nn.init.normal_(p, 0.0, 0.04)

    all_sd = model.state_dict()
    index: dict[str, str] = {}
    files: list[Path] = []
    lut5, lut3 = swiglu535.get_universal_luts("cpu")

    for i in range(-1, cfg.num_layers):
        prefix_match = ("pre_adapter.", "post_adapter.") if i == -1 else (f"block.layers.{i}.",)
        subset = {k: v for k, v in all_sd.items() if k.startswith(prefix_match)}
        out: dict[str, torch.Tensor] = {}
        if i <= 0:
            # Adapter shard (i=-1) and Layer 0 boundary shard (i=0) are verbatim!
            for k, v in subset.items():
                out[k] = v.contiguous()
        else:
            for k, v in subset.items():
                if k.endswith(".moe_mlp.W_gate_up"):
                    packed, scales, _, _ = swiglu535.pack_swiglu53_gate_up(v, lut5_i8=lut5, lut3_i8=lut3)
                    out[k + ".comfy_quant"] = _meta_u8({
                        "format": "swiglu_53_convrot",
                        "convrot": True,
                        "convrot_groupsize": 256,
                        "num_experts": v.shape[0],
                    })
                    out[k + ".weight"] = packed
                    out[k + ".weight_scale"] = scales
                    out[k + ".weight_lut5"] = lut5.clone()
                    out[k + ".weight_lut3"] = lut3.clone()
                elif k.endswith(".moe_mlp.W_down"):
                    lo, hi, scales, _ = swiglu535.pack_lm5_bitplane_down(v, lut5_i8=lut5)
                    out[k + ".comfy_quant"] = _meta_u8({
                        "format": "lm5_bp_convrot",
                        "convrot": True,
                        "convrot_groupsize": 256,
                        "num_experts": v.shape[0],
                    })
                    out[k + ".weight"] = lo
                    out[k + ".weight_hi"] = hi
                    out[k + ".weight_scale"] = scales
                    out[k + ".weight_lut5"] = lut5.clone()
                elif v.dtype == torch.bfloat16 and v.ndim == 2 and k.endswith(".weight"):
                    prefix = k.removesuffix(".weight")
                    q, s = swiglu535.quantize_int8_convrot(v)
                    out[prefix + ".comfy_quant"] = _meta_u8({
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 256,
                    })
                    out[prefix + ".weight"] = q
                    out[prefix + ".weight_scale"] = s
                else:
                    out[k] = v.contiguous()

        fname = f"model-{i + 2:05d}-of-{cfg.num_layers + 1:05d}.safetensors"
        fpath = root / fname
        save_file(out, fpath)
        files.append(fpath)
        for k in out:
            index[k] = fname

    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    save_file({"mean": torch.zeros(64), "std": torch.ones(64)}, root / "audio_latent_stats.safetensors")
    return files


class SwiGLU535CodecAndUnpackTests(unittest.TestCase):
    def test_import_hygiene_swiglu535_never_touches_cuda(self):
        code = """
import sys, torch
sys.path.insert(0, %r)

def _boom(*a, **kw):
    raise AssertionError("CUDA probing called eagerly at import time!")

orig_init = torch.cuda.is_initialized
torch.cuda.device_count = _boom
torch.cuda.get_device_capability = _boom
torch.cuda.get_device_properties = _boom
torch.cuda.mem_get_info = _boom

from backend import swiglu535, dist_stream, dist_parallel, fast_attention, sharded_weights, dense_overlay

assert not orig_init()
assert len(swiglu535.LUT5_VALUES) == 32 and len(swiglu535.LUT3_VALUES) == 8
print("SWIGLU535_IMPORT_OK")
""" % str(ROOT)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertIn("SWIGLU535_IMPORT_OK", res.stdout)

    def test_radix4_butterfly_matches_h256_and_weights_rotate(self):
        torch.manual_seed(11)
        for dim in (256, 512, 1024, 2048, 4096):
            with self.subTest(dim=dim):
                x = torch.randn(7, dim, dtype=torch.float32)
                ref_h256 = swiglu535.rotate256_weights(x)
                ref_weights = rotate(x)
                got_radix4 = swiglu535.rotate256_radix4_ref(x)
                torch.testing.assert_close(got_radix4, ref_h256, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(got_radix4, ref_weights, atol=2e-5, rtol=2e-5)
                # Orthonormal involution: R(R(x)) == x
                torch.testing.assert_close(swiglu535.rotate256_radix4_ref(got_radix4), x, atol=3e-5, rtol=3e-5)

    def test_pack_unpack_swiglu53_and_lm5_bp_parity(self):
        torch.manual_seed(23)
        e, f_dim, k_dim = 4, 64, 512
        w_gu = torch.randn(e, 2 * f_dim, k_dim, dtype=torch.bfloat16) * 0.1
        packed, scales, lut5, lut3 = swiglu535.pack_swiglu53_gate_up(w_gu)
        self.assertEqual(tuple(packed.shape), (e, f_dim, k_dim))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(scales.shape), (e, 2 * f_dim))
        self.assertEqual(tuple(lut5.shape), (32,))
        self.assertEqual(tuple(lut3.shape), (8,))

        # Unpack via weights.unpack matches manual LUT decode bit-for-bit
        unpacked = unpack("swiglu_53_convrot", [packed, scales, lut5, lut3])
        self.assertEqual(unpacked.shape, w_gu.shape)
        self.assertEqual(unpacked.dtype, torch.bfloat16)
        manual_g = lut5[(packed & 31).long()].float() * scales[:, :f_dim, None]
        manual_u = lut3[((packed >> 5) & 7).long()].float() * scales[:, f_dim:, None]
        manual = torch.cat((manual_g, manual_u), dim=1).bfloat16()
        self.assertTrue(torch.equal(unpacked.view(torch.uint16), manual.view(torch.uint16)))
        # Rotate back and check high cosine similarity (5-bit gate > 0.999, 3-bit up > 0.97)
        rec_gu = rotate(unpacked.float())
        cos_g = F.cosine_similarity(rec_gu[:, :f_dim].reshape(1, -1), w_gu[:, :f_dim].float().reshape(1, -1)).item()
        cos_u = F.cosine_similarity(rec_gu[:, f_dim:].reshape(1, -1), w_gu[:, f_dim:].float().reshape(1, -1)).item()
        self.assertGreater(cos_g, 0.998)
        self.assertGreater(cos_u, 0.975)

        # lm5_bp_convrot pack & unpack parity
        w_dn = torch.randn(e, 128, 256, dtype=torch.bfloat16) * 0.1
        lo, hi, s_dn, lut5_dn = swiglu535.pack_lm5_bitplane_down(w_dn)
        self.assertEqual(tuple(lo.shape), (e, 128, 128))
        self.assertEqual(tuple(hi.shape), (e, 128, 32))
        self.assertEqual(tuple(s_dn.shape), (e, 128))
        unpacked_dn = unpack("lm5_bp_convrot", [lo, hi, s_dn, lut5_dn])
        self.assertEqual(unpacked_dn.shape, w_dn.shape)
        self.assertEqual(unpacked_dn.dtype, torch.bfloat16)
        rec_dn = rotate(unpacked_dn.float())
        cos_dn = F.cosine_similarity(rec_dn.reshape(1, -1), w_dn.float().reshape(1, -1)).item()
        self.assertGreater(cos_dn, 0.998)

        # unpack._arguments validation & CPU fast_unpack guard
        self.assertIsNotNone(unpack_mod._arguments("swiglu_53_convrot", [packed, scales, lut5, lut3]))
        self.assertIsNone(unpack_mod._arguments("swiglu_53_convrot", [packed, scales[:, :-1], lut5, lut3]))
        self.assertIsNotNone(unpack_mod._arguments("lm5_bp_convrot", [lo, hi, s_dn, lut5_dn]))
        self.assertIsNone(unpack_mod._arguments("lm5_bp_convrot", [lo, hi[:, :, :-1], s_dn, lut5_dn]))
        self.assertIsNone(unpack_mod.fast_unpack("swiglu_53_convrot", [packed, scales, lut5, lut3]))
        self.assertIsNone(unpack_mod.fast_unpack("lm5_bp_convrot", [lo, hi, s_dn, lut5_dn]))
        self.assertIsNone(unpack_mod.fast_unpack("swiglu_53_convrot", []))

        # CUDA Triton wrappers cleanly return None on CPU tensors
        grp = FastGroups((4, 4, 4, 4))
        self.assertIsNone(swiglu535.unpack_swiglu53_to_int8([packed, scales, lut5, lut3]))
        self.assertIsNone(swiglu535.unpack_lm5_bp_to_int8([lo, hi, s_dn, lut5_dn]))
        self.assertIsNone(swiglu535.rotate256_quant_int8(torch.randn(4, 256, dtype=torch.bfloat16)))
        self.assertIsNone(swiglu535.swiglu7_rot256_quant_int8(torch.randn(4, 512, dtype=torch.bfloat16)))
        self.assertIsNone(swiglu535.fused_swiglu53_gate_up_swiglu(torch.randn(16, k_dim, dtype=torch.bfloat16), [packed, scales, lut5, lut3], grp))
        self.assertIsNone(
            swiglu535.fused_swiglu53_gate_up_swiglu_prequant(
                torch.zeros(16, k_dim, dtype=torch.int8), torch.ones(16), [packed, scales, lut5, lut3], grp
            )
        )

    def test_should_use_fused_gate_up_modes(self):
        grp_small = FastGroups((64, 64))
        with patch.dict(os.environ, {"MAGI2_SWIGLU535_MODE": "auto"}):
            self.assertTrue(swiglu535.should_use_fused_gate_up(grp_small))
        with patch.dict(os.environ, {"MAGI2_SWIGLU535_MODE": "2step"}):
            self.assertFalse(swiglu535.should_use_fused_gate_up(grp_small))
        with patch.dict(os.environ, {"MAGI2_SWIGLU535_MODE": "fused"}):
            self.assertTrue(swiglu535.should_use_fused_gate_up(grp_small))

    def test_is_shared_part_slice_bank_matrix_and_sharded_matrix(self):
        # Verify shared-part classification across all formats
        self.assertEqual([is_shared_part("swiglu_53_convrot", i, True) for i in range(4)], [False, False, True, True])
        self.assertEqual([is_shared_part("lm5_bp_convrot", i, True) for i in range(4)], [False, False, False, True])
        self.assertEqual([is_shared_part("asym_w4a8_int8", i, True) for i in range(4)], [False, False, False, True])
        self.assertEqual([is_shared_part("nvfp4", i, True) for i in range(3)], [False, False, False])
        self.assertEqual([is_shared_part("nvfp4", i, False) for i in range(3)], [False, False, True])

        torch.manual_seed(31)
        w_gu = torch.randn(8, 128, 256, dtype=torch.bfloat16)
        w_dn = torch.randn(8, 64, 256, dtype=torch.bfloat16)
        gu_p, gu_s, lut5, lut3 = swiglu535.pack_swiglu53_gate_up(w_gu)
        dn_lo, dn_hi, dn_s, _ = swiglu535.pack_lm5_bitplane_down(w_dn)

        # _slice_bank slices per-expert parts and preserves shared LUTs verbatim
        gu_sub = _slice_bank("swiglu_53_convrot", [gu_p, gu_s, lut5, lut3], 2, 5)
        self.assertEqual(gu_sub[0].shape, (3, 64, 256))
        self.assertEqual(gu_sub[1].shape, (3, 128))
        self.assertIs(gu_sub[2], lut5)
        self.assertIs(gu_sub[3], lut3)

        dn_sub = _slice_bank("lm5_bp_convrot", [dn_lo, dn_hi, dn_s, lut5], 2, 5)
        self.assertEqual(dn_sub[0].shape, (3, 64, 128))
        self.assertEqual(dn_sub[1].shape, (3, 64, 32))
        self.assertEqual(dn_sub[2].shape, (3, 64))
        self.assertIs(dn_sub[3], lut5)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "layer2.safetensors"
            save_file(
                {
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": _meta_u8(
                        {"format": "swiglu_53_convrot", "convrot_groupsize": 256, "num_experts": 8}
                    ),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight": gu_p,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale": gu_s,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut5": lut5,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut3": lut3,
                    "block.layers.2.mlp.moe_mlp.W_down.comfy_quant": _meta_u8(
                        {"format": "lm5_bp_convrot", "convrot_groupsize": 256, "num_experts": 8}
                    ),
                    "block.layers.2.mlp.moe_mlp.W_down.weight": dn_lo,
                    "block.layers.2.mlp.moe_mlp.W_down.weight_hi": dn_hi,
                    "block.layers.2.mlp.moe_mlp.W_down.weight_scale": dn_s,
                    "block.layers.2.mlp.moe_mlp.W_down.weight_lut5": lut5.clone(),
                },
                p,
            )
            with safe_open(p, framework="pt", device="cpu") as f:
                m_gu = Matrix(f, "block.layers.2.mlp.moe_mlp.W_gate_up", (8, 128, 256), source=p)
                sm_gu = ShardedMatrix(
                    f, "block.layers.2.mlp.moe_mlp.W_gate_up", (8, 128, 256), source=p, expert_slice=(4, 8)
                )
                m_dn = Matrix(f, "block.layers.2.mlp.moe_mlp.W_down", (8, 64, 256), source=p)
                sm_dn = ShardedMatrix(
                    f, "block.layers.2.mlp.moe_mlp.W_down", (8, 64, 256), source=p, expert_slice=(4, 8)
                )
                self.assertTrue(m_gu.rotated and sm_gu.rotated and m_dn.rotated and sm_dn.rotated)
                self.assertEqual(sm_gu.shape, (4, 128, 256))
                self.assertEqual(sm_dn.shape, (4, 64, 256))

                # Unpack parity between Matrix[5:7] and ShardedMatrix[1:3] (same global experts 5..7)
                self.assertTrue(
                    torch.equal(
                        unpack("swiglu_53_convrot", m_gu.read(5, 7)),
                        unpack("swiglu_53_convrot", sm_gu.read(1, 3)),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        unpack("lm5_bp_convrot", m_dn.read(5, 7)),
                        unpack("lm5_bp_convrot", sm_dn.read(1, 3)),
                    )
                )
                # File specs for shared LUT parts keep full byte length regardless of slice
                specs_gu = sm_gu.read_file_specs(1, 3)
                specs_dn = sm_dn.read_file_specs(1, 3)
                if specs_gu is not None:
                    self.assertEqual(specs_gu[2][2], 32)
                    self.assertEqual(specs_gu[3][2], 8)
                if specs_dn is not None:
                    self.assertEqual(specs_dn[3][2], 32)

    def test_detect_checkpoint_format_on_mixed_precision_swiglu535(self):
        """SwiGLU-535 has BF16 Layer 0/39, INT8 Layer 1/38, and SwiGLU-535 Layers 2..37."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            f0 = p / "model-00001-of-00005.safetensors"
            f1 = p / "model-00002-of-00005.safetensors"  # L00 verbatim BF16
            f2 = p / "model-00003-of-00005.safetensors"  # L01 int8_tensorwise
            f3 = p / "model-00004-of-00005.safetensors"  # L02 swiglu_53_convrot + int8 dense
            f4 = p / "model-00005-of-00005.safetensors"  # L39 verbatim BF16
            save_file({"pre_adapter.w": torch.zeros(4)}, f0)
            save_file({"block.layers.0.attention.linear_qkv.weight": torch.zeros((4, 256), dtype=torch.bfloat16)}, f1)
            save_file(
                {
                    "block.layers.1.attention.linear_qkv.weight": torch.zeros((4, 256), dtype=torch.int8),
                    "block.layers.1.attention.linear_qkv.comfy_quant": _meta_u8({"format": "int8_tensorwise"}),
                },
                f2,
            )
            save_file(
                {
                    "block.layers.2.attention.linear_qkv.weight": torch.zeros((4, 256), dtype=torch.int8),
                    "block.layers.2.attention.linear_qkv.comfy_quant": _meta_u8({"format": "int8_tensorwise"}),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": _meta_u8(
                        {"format": "swiglu_53_convrot", "num_experts": 4}
                    ),
                    "block.layers.2.mlp.moe_mlp.W_down.comfy_quant": _meta_u8(
                        {"format": "lm5_bp_convrot", "num_experts": 4}
                    ),
                },
                f3,
            )
            save_file({"block.layers.39.attention.linear_qkv.weight": torch.zeros((4, 256), dtype=torch.bfloat16)}, f4)

            self.assertEqual(detect_checkpoint_format([f0, f1, f2, f3, f4]), "swiglu_53_convrot")
            # Even if MoE shard is at index 1 (2-layer synthetic checkpoint), still detected!
            self.assertEqual(detect_checkpoint_format([f0, f1, f3]), "swiglu_53_convrot")
            # Pure BF16 shards return "bf16"
            self.assertEqual(detect_checkpoint_format([f0, f1, f4]), "bf16")
            # Pure INT8 dense-only shards return "int8_tensorwise"
            self.assertEqual(detect_checkpoint_format([f0, f2]), "int8_tensorwise")


class DirectPreadStep1CachingTests(unittest.TestCase):
    def test_sharded_host_cache_direct_pread_parity_and_pool_shutdown(self):
        """Verify direct multi-threaded pread Step-1 caching matches mmap bit-for-bit on CPU."""
        torch.manual_seed(42)
        # > 4 MiB total weight payload so chunked multi-threaded pread pool (> _PREAD_CHUNK_BYTES) is exercised!
        e, f_dim, k_dim = 8, 256, 4096  # 8 * 256 * 4096 = 8 MiB uint8!
        packed = torch.randint(0, 256, (e, f_dim, k_dim), dtype=torch.uint8)
        scales = torch.randn(e, 2 * f_dim, dtype=torch.float32)
        lut5, lut3 = swiglu535.get_universal_luts("cpu")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big_layer.safetensors"
            save_file(
                {
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": _meta_u8(
                        {"format": "swiglu_53_convrot", "convrot_groupsize": 256, "num_experts": e}
                    ),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight": packed,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale": scales,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut5": lut5,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut3": lut3,
                },
                p,
            )

            # Verify rank_uncached_file_ranges shards the big weight across ranks cleanly
            r0 = rank_uncached_file_ranges(p, rank=0, world_size=2, min_bytes=1024)
            r1 = rank_uncached_file_ranges(p, rank=1, world_size=2, min_bytes=1024)
            self.assertTrue(r0 and r1)
            self.assertLess(r0[0][0], r1[0][0])

            # Test both full bank and rank-sharded slice (4..8) via ShardedHostCache direct pread
            for eslice in (None, (4, 8)):
                with self.subTest(expert_slice=eslice):
                    cache = ShardedHostCache(torch.device("cpu"), ram_gb=1.0)
                    try:
                        with safe_open(p, framework="pt", device="cpu") as f:
                            with patch.object(cache, "_pread_into", wraps=cache._pread_into) as spy_pread:
                                sm = ShardedMatrix(
                                    f,
                                    "block.layers.2.mlp.moe_mlp.W_gate_up",
                                    (e, 2 * f_dim, k_dim),
                                    cache=cache,
                                    source=p,
                                    expert_slice=eslice,
                                )
                            # Direct pread must have been invoked for the weight tensor (on Linux with libc pread)
                            self.assertGreaterEqual(spy_pread.call_count, 1)
                            expected_p = packed if eslice is None else packed[eslice[0] : eslice[1]]
                            expected_s = scales if eslice is None else scales[eslice[0] : eslice[1]]
                            self.assertTrue(torch.equal(sm.parts[0], expected_p))
                            self.assertTrue(torch.equal(sm.parts[1], expected_s))
                            self.assertTrue(torch.equal(sm.parts[2], lut5))
                            self.assertTrue(torch.equal(sm.parts[3], lut3))
                            self.assertGreater(cache.ram_used, 0)
                            # Freezing cache shuts down pread thread pool cleanly
                            cache.frozen = True
                            self.assertIsNone(cache._pread_pool)
                    finally:
                        cache.close()


class SwiGLU535DistAndAttentionDispatchTests(unittest.TestCase):
    def test_parallel_plan_swiglu535_fast_lossless_and_b300(self):
        swap = requested_limits()
        caps = {"nccl": True, "triton": True, "sage_fp8_cuda": True, "sage_fp16_cuda": True}

        # Fast mode on 4x RTX 5090 -> int8_w8a8 + sage_cuda_fp8 + int8 comm
        gpus_5090 = [GPUInfo(i, "NVIDIA GeForce RTX 5090", (12, 0), 32.0, 31.2) for i in range(4)]
        p_fast = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="fast"),
            swap,
            100_000,
            ckpt_bytes=int(256.8 * _GIB),
            ckpt_format="swiglu_53_convrot",
            gpus=gpus_5090,
            avail_ram_bytes=int(280 * _GIB),
            caps=caps,
            platform_name="linux",
        )
        self.assertEqual(p_fast.gemm_backend, "int8_w8a8")
        self.assertEqual(p_fast.attn_backend, "sage_cuda_fp8")
        self.assertEqual(p_fast.quant_comm, "int8")
        self.assertFalse(p_fast.partial_fit)

        # Lossless mode -> pure BF16 attention, GEMM, and comm (no INT8 compression!)
        p_lossless = plan_parallel(
            ParallelConfig(gpus="4", speed_mode="lossless"),
            swap,
            100_000,
            ckpt_bytes=int(256.8 * _GIB),
            ckpt_format="swiglu_53_convrot",
            gpus=gpus_5090,
            avail_ram_bytes=int(280 * _GIB),
            caps=caps,
            platform_name="linux",
        )
        self.assertEqual(p_lossless.attn_backend, "fa2")
        self.assertEqual(p_lossless.gemm_backend, "triton_v2")
        self.assertEqual(p_lossless.quant_comm, "none")
        self.assertFalse(p_lossless.use_fused_ops)

        # Blackwell Ultra (sm_103 / B300) -> avoids INT8 Tensor Core cliff automatically
        gpus_b300 = [GPUInfo(i, "NVIDIA B300", (10, 3), 268.0, 265.0) for i in range(2)]
        p_b300 = plan_parallel(
            ParallelConfig(gpus="2", speed_mode="fast"),
            swap,
            100_000,
            ckpt_bytes=int(256.8 * _GIB),
            ckpt_format="swiglu_53_convrot",
            gpus=gpus_b300,
            avail_ram_bytes=int(500 * _GIB),
            caps=caps,
            platform_name="linux",
        )
        self.assertEqual(p_b300.attn_backend, "fa2")
        self.assertEqual(p_b300.gemm_backend, "cublas")
        self.assertEqual(p_b300.quant_comm, "none")

    def test_seq_to_head_async_lossless_vs_int8_dispatch_cpu(self):
        # W=1 returns input unchanged
        ctx1 = DistContext(world_size=1, rank=0, device=torch.device("cpu"), quant_comm="int8")
        x1 = torch.randn(4, 8, 16, dtype=torch.bfloat16)
        out1, ev1 = ctx1.seq_to_head_async(x1)
        self.assertIs(out1, x1)
        self.assertIsNone(ev1)

        # Mocked W=2 all_to_all_single (identity copy simulating symmetric peer) to verify
        # lossless mode stays pure BF16 while int8 mode quantizes & round-trips accurately.
        torch.manual_seed(7)
        x = torch.randn(6, 4, 32, dtype=torch.bfloat16)
        seen_dtypes_lossless: list[torch.dtype] = []
        seen_dtypes_int8: list[torch.dtype] = []

        def fake_a2a(recv, send, group=None):
            seen_dtypes_lossless.append(send.dtype)
            recv.copy_(send)

        ctx_lossless = DistContext(world_size=2, rank=0, device=torch.device("cpu"), quant_comm="none")
        with patch("backend.dist_parallel.dist.all_to_all_single", side_effect=fake_a2a):
            y_bf16, ev = ctx_lossless.seq_to_head_async(x)
        self.assertIsNone(ev)
        self.assertEqual(seen_dtypes_lossless, [torch.bfloat16])
        expected = x.view(6, 2, 2, 32).transpose(0, 1).reshape(12, 2, 32)
        self.assertTrue(torch.equal(y_bf16, expected))

        def fake_a2a_i8(recv, send, group=None):
            seen_dtypes_int8.append(send.dtype)
            recv.copy_(send)

        ctx_i8 = DistContext(world_size=2, rank=0, device=torch.device("cpu"), quant_comm="int8")
        with patch("backend.dist_parallel.dist.all_to_all_single", side_effect=fake_a2a_i8):
            y_i8, ev_i8 = ctx_i8.seq_to_head_async(x)
        self.assertIsNone(ev_i8)
        self.assertEqual(seen_dtypes_int8, [torch.int8, torch.float32])
        cos = F.cosine_similarity(y_i8.float().reshape(1, -1), expected.float().reshape(1, -1)).item()
        self.assertGreater(cos, 0.9999)

    def test_fast_attention_zero_sync_fp32_sagefp8_and_two_tier_retry(self):
        """Verify 720p zero-sync FP32 SageFP8 skips isfinite syncs by default, obeys env opt-in,
        and preserves 2-tier nonfinite retry at 480p."""
        # 1. 720p (valid > 250_000): uses pv_accum_dtype='fp32' with ZERO torch.isfinite calls by default!
        # A 250_001-row 1-head dim-8 tensor is only ~4 MB on CPU and exercises the exact >250k branch.
        q720 = torch.zeros(250_001, 1, 8, dtype=torch.bfloat16)
        k720 = torch.zeros(250_001, 1, 8, dtype=torch.bfloat16)
        v720 = torch.zeros(250_001, 1, 8, dtype=torch.bfloat16)
        s720 = torch.zeros(1, dtype=torch.float32)
        calls_720 = []

        def fake_fp8_720(qv, kv, vv, **kw):
            calls_720.append(kw["pv_accum_dtype"])
            return torch.ones_like(qv), torch.zeros(1, 1, qv.shape[1], dtype=torch.float32)

        with (
            patch.object(fast_attention, "_get_sage_lib", return_value=SimpleNamespace(sageattn_qk_int8_pv_fp8_cuda=fake_fp8_720)),
            patch.object(fast_attention, "triton", None),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch("torch.Tensor.is_cuda", new=True),
            patch("torch.isfinite", wraps=torch.isfinite) as spy_finite,
            patch.dict(os.environ, {"MAGI2_SAGE_CHECK_FP32": "0"}),
        ):
            out = fast_attention.sage_sink_attention_cuda(q720, k720, v720, s720, 250_001, pv_dtype="fp8")
        self.assertIsNotNone(out)
        self.assertEqual(calls_720, ["fp32"])
        self.assertEqual(spy_finite.call_count, 0)

        # 2. 720p with MAGI2_SAGE_CHECK_FP32=1 checks isfinite and falls back to fa2 on NaN!
        calls_opt = []

        def fake_fp8_nan(qv, kv, vv, **kw):
            calls_opt.append(kw["pv_accum_dtype"])
            return torch.full_like(qv, float("nan")), torch.zeros(1, 1, qv.shape[1], dtype=torch.float32)

        with (
            patch.object(fast_attention, "_get_sage_lib", return_value=SimpleNamespace(sageattn_qk_int8_pv_fp8_cuda=fake_fp8_nan)),
            patch.object(fast_attention, "triton", None),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch("torch.Tensor.is_cuda", new=True),
            patch.object(fast_attention, "fa2_sink_attention", return_value=torch.zeros_like(q720)) as mock_fa2,
            patch.dict(os.environ, {"MAGI2_SAGE_CHECK_FP32": "1"}),
        ):
            out_fb = fast_attention.sage_sink_attention_cuda(q720, k720, v720, s720, 250_001, pv_dtype="fp8")
        self.assertEqual(calls_opt, ["fp32"])
        mock_fa2.assert_called_once()
        self.assertTrue(torch.isfinite(out_fb).all())

        # 3. 480p (valid <= 250_000): starts with fp32+fp16; on NaN retries in fp32 and succeeds without fa2!
        q480 = torch.zeros(16, 1, 8, dtype=torch.bfloat16)
        k480 = torch.zeros(16, 1, 8, dtype=torch.bfloat16)
        v480 = torch.zeros(16, 1, 8, dtype=torch.bfloat16)
        s480 = torch.zeros(1, dtype=torch.float32)
        calls_480 = []

        def fake_fp8_retry_succeeds(qv, kv, vv, **kw):
            calls_480.append(kw["pv_accum_dtype"])
            if kw["pv_accum_dtype"] == "fp32+fp16":
                return torch.full_like(qv, float("nan")), torch.zeros(1, 1, qv.shape[1], dtype=torch.float32)
            return torch.ones_like(qv), torch.zeros(1, 1, qv.shape[1], dtype=torch.float32)

        with (
            patch.object(fast_attention, "_get_sage_lib", return_value=SimpleNamespace(sageattn_qk_int8_pv_fp8_cuda=fake_fp8_retry_succeeds)),
            patch.object(fast_attention, "triton", None),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch("torch.Tensor.is_cuda", new=True),
            patch.object(fast_attention, "fa2_sink_attention") as mock_fa2,
        ):
            out480 = fast_attention.sage_sink_attention_cuda(q480, k480, v480, s480, 16, pv_dtype="fp8")
        self.assertEqual(calls_480, ["fp32+fp16", "fp32"])
        mock_fa2.assert_not_called()
        self.assertTrue(torch.isfinite(out480).all())

    @torch.inference_mode()
    def test_swiglu535_end_to_end_single_vs_gloo_w2_parity(self):
        """Full 2-layer SwiGLU-535 (BF16 L0 + INT8 dense & 535 MoE L1): W=1 single-GPU vs W=2 Gloo parity."""
        cfg = _tiny_swiglu535_cfg(num_heads_kv=8, num_heads_moe=4)
        width, height, seconds, fps, steps, seed = 32, 32, 0.2, 12.5, 2, 13

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = _build_synthetic_swiglu535_checkpoint(root, cfg)
            self.assertEqual(detect_checkpoint_format(files), "swiglu_53_convrot")

            from backend.data_proxy import References, Sequence
            from backend.sampler import _noise
            from backend.stream import config as load_full_cfg

            t, a = lengths(seconds, fps)
            grid = (t, height // 16, width // 16)
            ec = load_full_cfg().evaluation_config
            schedule = torch.linspace(1.0, 0.0, steps + 1)
            vt = ec.shift * schedule / (1 + (ec.shift - 1) * schedule)
            at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1) * schedule)

            # Check both unpadded (valid=32, bit-exact) and padded (valid=31, exercises pad masking)
            for n_txt, min_cos in ((6, 0.999999), (5, 0.9999)):
                with self.subTest(n_txt=n_txt):
                    torch.manual_seed(77)
                    text = torch.randn(n_txt, cfg.text_in_channels)
                    ref_v = _noise((48, *grid), seed, "base_video", "cpu")
                    ref_a = _noise((a, 64), seed, "base_audio", "cpu")
                    seq = Sequence(ec.data_proxy_config, grid=grid, fps=fps, stride=4, audio_len=a,
                                   text=text, refs=References(), device=torch.device("cpu"))
                    model = StreamingTransformer(root, Swap(2, 16, False, False, 0, 0), "cpu",
                                                 lambda: None, lambda: None, cfg, files=files)
                    try:
                        for i in range(steps):
                            v, u = seq.forward(model, ref_v, vt[i].repeat(t), ref_a, float(at[i]))
                            ref_v.sub_(v * (vt[i] - vt[i + 1]))
                            ref_a.sub_(u * (at[i] - at[i + 1]))
                    finally:
                        model.close()

                    plan = ParallelPlan(
                        world_size=2,
                        gpu_ids=(),
                        dist_backend="gloo",
                        use_v2_single_gpu=False,
                        attn_backend="fa2",
                        gemm_backend="cublas",
                        quant_comm="none",
                        use_fused_ops=False,
                        swap=Swap(2, 16, False, False, ram_cache_gb=0.5, vram_cache_gb=0.0),
                        vram_cache_gb=0.0,
                        pinned_ram_gb=0.0,
                        ram_cache_gb=0.5,
                        vram_reserve_gb=0.0,
                        moe_only_host=False,
                        partial_fit=False,
                        ckpt_format="swiglu_53_convrot",
                        ckpt_gib=0.05,
                        effective_usable_gib=16.0,
                    )
                    pool = ParallelWorkerPool(2, (), dist_backend="gloo")
                    try:
                        pool.start()
                        got_v, got_a, stats = pool.run_sample(
                            root=root, files=files, swap=plan.swap, text=text,
                            width=width, height=height, seconds=seconds, fps=fps, steps=steps, seed=seed,
                            plan=plan, arch_cfg=cfg, keep_cache=False,
                        )
                    finally:
                        pool.close()

                    self.assertEqual(stats["world_size"], 2)
                    self.assertTrue(torch.isfinite(got_v).all() and torch.isfinite(got_a).all())
                    cos_v = float(F.cosine_similarity(ref_v.double().reshape(1, -1), got_v.double().reshape(1, -1)).item())
                    cos_a = float(F.cosine_similarity(ref_a.double().reshape(1, -1), got_a.double().reshape(1, -1)).item())
                    self.assertGreaterEqual(cos_v, min_cos, f"SwiGLU-535 W=2 n_txt={n_txt} video cos={cos_v}")
                    self.assertGreaterEqual(cos_a, min_cos, f"SwiGLU-535 W=2 n_txt={n_txt} audio cos={cos_a}")


class SwiGLU535DenseOverlayAndDownloadTests(unittest.TestCase):
    def test_quant_base_of_key_includes_swiglu535_suffixes(self):
        self.assertEqual(_quant_base_of_key("block.layers.2.mlp.moe_mlp.W_down.weight_hi"), "block.layers.2.mlp.moe_mlp.W_down")
        self.assertEqual(_quant_base_of_key("block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut5"), "block.layers.2.mlp.moe_mlp.W_gate_up")
        self.assertEqual(_quant_base_of_key("block.layers.2.mlp.moe_mlp.W_gate_up.weight_lut3"), "block.layers.2.mlp.moe_mlp.W_gate_up")

    def test_dense_overlay_skips_swiglu535_silently_without_warning_or_download(self):
        cfg = _tiny_swiglu535_cfg()
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            swiglu_dir = parent / "MAGI-2-SwiGLU-535"
            swiglu_dir.mkdir()
            files = _build_synthetic_swiglu535_checkpoint(swiglu_dir, cfg)

            # Even if a stale sidecar exists in the SwiGLU-535 folder, it MUST NOT be applied!
            save_file(
                {
                    "block.layers.0.attention.linear_qkv.weight": torch.zeros((4, 4), dtype=torch.int8),
                    "block.layers.0.attention.linear_qkv.weight_scale": torch.ones((4, 1), dtype=torch.float32),
                    "block.layers.0.attention.linear_qkv.comfy_quant": _meta_u8({"format": "int8_tensorwise"}),
                },
                swiglu_dir / OVERLAY_FILENAME,
            )

            self.assertTrue(is_dense_protected(swiglu_dir, files=files, layers=cfg.num_layers))
            self.assertIsNone(find_existing_overlay(swiglu_dir, files=files, layers=cfg.num_layers))

            # mode="auto" returns None with ZERO "running 4-bit checkpoint" log tip!
            with self.assertNoLogs("backend.dense_overlay", level=logging.INFO):
                self.assertIsNone(resolve_dense_overlay(swiglu_dir, "auto", files=files))

            # mode="download" returns None and NEVER calls download_int8_dense_overlay!
            with patch("backend.dense_overlay.download_int8_dense_overlay") as dl_mock:
                self.assertIsNone(resolve_dense_overlay(swiglu_dir, "download", files=files))
                dl_mock.assert_not_called()

            # download.py --upgrade-dense-int8 skips SwiGLU-535 cleanly without network access
            with (
                patch("sys.argv", ["download.py", "--upgrade-dense-int8", str(swiglu_dir), "--dry-run"]),
                patch("backend.dense_overlay.plan_remote_int8_dense_overlay") as plan_mock,
                patch("backend.dense_overlay.is_dense_protected", return_value=True),
                redirect_stdout(StringIO()) as out,
            ):
                download.main()
            plan_mock.assert_not_called()
            self.assertIn("no dense overlay needed", out.getvalue())

    def test_download_swiglu535_dry_run(self):
        def fake_info(self, repo, **kwargs):
            names = {
                "Qwen/Qwen3.5-27B": ["model.safetensors-00001-of-00011.safetensors", "README.md"],
                "sand-ai/MAGI-2-TurboVAED": ["model.safetensors"],
                "earlab/EAR_VAE": ["pretrained_weight/ear_vae_44k.pyt"],
            }.get(
                repo,
                ["audio_latent_stats.safetensors", "model.safetensors.index.json"]
                + [f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42)],
            )
            return SimpleNamespace(sha="commit", siblings=[SimpleNamespace(rfilename=k, size=10**9) for k in names])

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(download.HfApi, "model_info", fake_info),
            patch.object(download, "snapshot_download") as snap,
            patch.object(download, "hf_hub_download") as single,
        ):
            args = ["download.py", "--models-dir", tmp, "--format", "swiglu535", "--dry-run"]
            with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
                download.main()
            text = out.getvalue()
            self.assertIn("mesmertech/MAGI-2-SwiGLU-535", text)
            self.assertNotIn("dense overlay", text)
            self.assertIn("No model files downloaded.", text)
            snap.assert_not_called()
            single.assert_not_called()


if __name__ == "__main__":
    unittest.main()
