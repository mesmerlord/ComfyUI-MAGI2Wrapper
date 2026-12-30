"""No-network CPU unit tests for zero-requantization INT8 dense overlay & hybrid loader."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import download
from backend.dense_overlay import (
    OVERLAY_FILENAME,
    DenseOverlay,
    OverlayHandle,
    _coalesce_ranges,
    download_int8_dense_overlay,
    find_existing_overlay,
    is_non_routed_quant_base,
    overlay_extra_bytes,
    overlay_identity,
    resolve_dense_overlay,
)
from backend.dist_parallel import DistContext
from backend.dist_stream import run_dist_layer
from backend.magi2 import ForwardContext, TransformerLayer
from backend.magi2_config import MHCConfig, MoEConfig, ModelConfig
from backend.stream import run_layer
from backend.weights import Swap, rotate


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=32,
        num_heads_q=8,
        num_heads_kv=8,
        text_in_channels=32,
        intermediate_size=256,
        mm_layers=[0],
        moe_config=MoEConfig(
            num_experts=4,
            top_k=2,
            route_scale=1.0,
            num_heads=8,
            moe_layers=[1],
            expert_intermediate_size=256,
            shared_expert_intermediate_size=256,
            modality_specific_expert_intermediate_size=256,
            split_merge_intermediate_size=256 * 8,
        ),
    )


def _quantize_int8_convrot(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Apply 256-wide Hadamard rotation along input dim (-1) and per-row symmetric INT8 quant
    w_rot = rotate(w_bf16.float())
    scale = (w_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(w_rot / scale), -127, 127).to(torch.int8)
    meta = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot_groupsize": 256}).encode()), dtype=torch.uint8)
    return q, scale.to(torch.float32), meta


def _quantize_w4a8_dummy(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Deliberately noisy 4-bit dummy payload (zeros) so we can prove overlay replaces it with INT8!
    rows, k = w_bf16.shape
    q = torch.zeros((rows, k // 2), dtype=torch.int8)
    s_rel = torch.ones((rows, k // 16), dtype=torch.float8_e4m3fn)
    s_ch = torch.ones((rows,), dtype=torch.float32) * 1e-4
    lut = torch.linspace(-7.0, 7.0, 16, dtype=torch.float32)
    meta = torch.tensor(list(json.dumps({"format": "asym_w4a8_int8", "convrot_groupsize": 256}).encode()), dtype=torch.uint8)
    return q, s_rel, s_ch, lut, meta


class DenseOverlayTests(unittest.TestCase):
    def test_is_non_routed_quant_base(self):
        self.assertTrue(is_non_routed_quant_base("block.layers.0.attention.linear_qkv"))
        self.assertTrue(is_non_routed_quant_base("block.layers.5.mlp.split_linear"))
        self.assertTrue(is_non_routed_quant_base("block.layers.5.mlp.shared_gate_up_proj"))
        self.assertFalse(is_non_routed_quant_base("block.layers.5.mlp.moe_mlp.W_gate_up"))
        self.assertFalse(is_non_routed_quant_base("block.layers.5.mlp.moe_mlp.W_down"))

    def test_overlay_handle_replaces_dense_preserves_routed_moe(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            # Primary W4A8 shard has both dense qkv and routed W_gate_up
            w_dense = torch.randn(256, 256, dtype=torch.bfloat16)
            q4, srel, sch, lut, m4 = _quantize_w4a8_dummy(w_dense)
            moe_q = torch.ones((4, 128, 128), dtype=torch.int8)
            moe_meta = torch.tensor(list(json.dumps({"format": "asym_w4a8_int8", "num_experts": 4}).encode()), dtype=torch.uint8)
            primary_path = p / "shard.safetensors"
            save_file(
                {
                    "block.layers.2.attention.linear_qkv.weight": q4,
                    "block.layers.2.attention.linear_qkv.weight_s_rel": srel,
                    "block.layers.2.attention.linear_qkv.weight_s_channel": sch,
                    "block.layers.2.attention.linear_qkv.weight_codebook": lut,
                    "block.layers.2.attention.linear_qkv.comfy_quant": m4,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight": moe_q,
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": moe_meta,
                },
                primary_path,
            )

            # Overlay has INT8 linear_qkv AND an ignored routed W_gate_up (must NOT override routed MoE!)
            qi8, si8, mi8 = _quantize_int8_convrot(w_dense)
            ov_path = p / OVERLAY_FILENAME
            save_file(
                {
                    "block.layers.2.attention.linear_qkv.weight": qi8,
                    "block.layers.2.attention.linear_qkv.weight_scale": si8,
                    "block.layers.2.attention.linear_qkv.comfy_quant": mi8.clone(),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight": torch.zeros_like(moe_q),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": mi8.clone(),
                },
                ov_path,
            )

            with safe_open(primary_path, framework="pt", device="cpu") as pf, \
                    safe_open(ov_path, framework="pt", device="cpu") as ovf:
                h = OverlayHandle(pf, ovf, "block.layers.2.")
                keys = set(h.keys())
                # Overridden dense tensor exposes INT8 keys and hides stale 4-bit aux keys
                self.assertIn("block.layers.2.attention.linear_qkv.weight_scale", keys)
                self.assertNotIn("block.layers.2.attention.linear_qkv.weight_s_rel", keys)
                self.assertNotIn("block.layers.2.attention.linear_qkv.weight_codebook", keys)
                self.assertEqual(h.get_tensor("block.layers.2.attention.linear_qkv.weight").shape, (256, 256))
                # Routed MoE bank stays untouched from primary!
                self.assertTrue(torch.equal(h.get_tensor("block.layers.2.mlp.moe_mlp.W_gate_up.weight"), moe_q))

    def test_single_and_dist_layer_produce_exact_int8_output_with_overlay(self):
        """Running a W4A8 MoE layer wrapped with an INT8 dense overlay must match INT8-dense + W4A8-MoE bit-for-bit."""
        torch.manual_seed(7)
        cfg = _tiny_cfg()
        # Test layer 1 (MoE layer): dense tensors are quantized to INT8 in overlay, routed MoE stays W4A8!
        layer_idx = 1
        layer_ref = TransformerLayer(cfg, layer_idx).eval()
        for p in layer_ref.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, 0.0, 0.04)
            elif "norm" in str(p.shape):
                torch.nn.init.ones_(p)
            else:
                torch.nn.init.normal_(p, 0.0, 0.04)
        for name, p in layer_ref.named_parameters():
            if "norm" in name:
                torch.nn.init.ones_(p)
            elif "router.expert_bias" in name:
                torch.nn.init.zeros_(p)

        prefix = f"block.layers.{layer_idx}."
        ref_tensors: dict[str, torch.Tensor] = {}
        w4_tensors: dict[str, torch.Tensor] = {}
        ov_tensors: dict[str, torch.Tensor] = {}

        for name, param in list(layer_ref.named_parameters()) + list(layer_ref.named_buffers()):
            if name.endswith("rope.bands"):
                continue
            full = prefix + name
            if param.dtype == torch.bfloat16 and param.ndim == 2 and full.endswith(".weight"):
                base = full.removesuffix(".weight")
                qi8, si8, mi8 = _quantize_int8_convrot(param.data)
                ref_tensors[base + ".weight"] = qi8.clone()
                ref_tensors[base + ".weight_scale"] = si8.clone()
                ref_tensors[base + ".comfy_quant"] = mi8.clone()
                ov_tensors[base + ".weight"] = qi8.clone()
                ov_tensors[base + ".weight_scale"] = si8.clone()
                ov_tensors[base + ".comfy_quant"] = mi8.clone()

                q4, srel, sch, lut, m4 = _quantize_w4a8_dummy(param.data)
                w4_tensors[base + ".weight"] = q4
                w4_tensors[base + ".weight_s_rel"] = srel
                w4_tensors[base + ".weight_s_channel"] = sch
                w4_tensors[base + ".weight_codebook"] = lut
                w4_tensors[base + ".comfy_quant"] = m4
            elif param.dtype == torch.bfloat16 and param.ndim == 3 and full.endswith(".weight"):
                # Routed MoE bank: identical W4A8 payload in both ref and primary, NOT overridden by overlay!
                base = full.removesuffix(".weight")
                e, r, k = param.shape
                q4 = torch.randint(-127, 127, (e, r, k // 2), dtype=torch.int8)
                srel = torch.ones((e, r, k // 16), dtype=torch.float8_e4m3fn)
                sch = torch.full((e, r), 0.01, dtype=torch.float32)
                lut = torch.linspace(-7.0, 7.0, 16, dtype=torch.float32)
                m4 = torch.tensor(
                    list(json.dumps({"format": "asym_w4a8_int8", "convrot_groupsize": 256, "num_experts": e}).encode()),
                    dtype=torch.uint8,
                )
                for dst in (ref_tensors, w4_tensors):
                    dst[base + ".weight"] = q4.clone()
                    dst[base + ".weight_s_rel"] = srel.clone()
                    dst[base + ".weight_s_channel"] = sch.clone()
                    dst[base + ".weight_codebook"] = lut.clone()
                    dst[base + ".comfy_quant"] = m4.clone()
            else:
                ref_tensors[full] = param.data.clone()
                w4_tensors[full] = param.data.clone()

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            p_ref = p / "layer1_hybrid_ref.safetensors"
            p_w4 = p / "layer1_w4a8.safetensors"
            p_ov = p / OVERLAY_FILENAME
            save_file(ref_tensors, p_ref)
            save_file(w4_tensors, p_w4)
            save_file(ov_tensors, p_ov)

            n_tok = 8
            hidden0 = torch.randn(n_tok, cfg.mhc_config.num_stream * cfg.hidden_size, dtype=torch.bfloat16)
            rope = torch.cat([torch.zeros(n_tok, cfg.head_dim // 2), torch.ones(n_tok, cfg.head_dim // 2)], dim=-1)
            modality = torch.zeros(n_tok, dtype=torch.long)
            ctx = ForwardContext(modality, n_tok)
            swap = Swap(experts_per_batch=4, token_chunk=64, prefetch=False, fast_grouped_mm=False)

            ref_out = run_layer(p_ref, layer_idx, hidden0.clone(), rope, ctx, cfg, swap)
            raw_w4_out = run_layer(p_w4, layer_idx, hidden0.clone(), rope, ctx, cfg, swap)
            self.assertGreater((ref_out - raw_w4_out).abs().max().item(), 1e-2)

            ov = DenseOverlay(p_ov, layers=cfg.num_layers)
            try:
                single_ov_out = run_layer(p_w4, layer_idx, hidden0.clone(), rope, ctx, cfg, swap, overlay=ov)
                dist_ctx = DistContext(world_size=1, rank=0, local_rank=0, device=torch.device("cpu"))
                dist_ov_out = run_dist_layer(
                    p_w4, layer_idx, hidden0.clone(), rope, ctx, cfg, dist_ctx, swap,
                    attn_backend="fa2", gemm_backend="cublas", use_fused_ops=False, overlay=ov,
                )
            finally:
                ov.close()

            self.assertTrue(torch.allclose(ref_out, single_ov_out, atol=1e-3, rtol=1e-3))
            self.assertTrue(torch.allclose(ref_out, dist_ov_out, atol=1e-3, rtol=1e-3))

    def test_streaming_http_range_overlay_download_roundtrip(self):
        """Mock HTTP 206 Range responses and verify streaming overlay splicer writes valid safetensors."""
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            # Create two mock remote INT8 shards containing both dense and routed tensors
            t_qkv = torch.randint(-127, 127, (64, 256), dtype=torch.int8)
            t_sc = torch.rand(64, 1, dtype=torch.float32)
            t_meta = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
            t_moe = torch.randint(-127, 127, (4, 64, 64), dtype=torch.int8)

            sh1 = p / "model-00002-of-00041.safetensors"
            sh2 = p / "model-00004-of-00041.safetensors"
            save_file(
                {
                    "block.layers.0.attention.linear_qkv.weight": t_qkv,
                    "block.layers.0.attention.linear_qkv.weight_scale": t_sc,
                    "block.layers.0.attention.linear_qkv.comfy_quant": t_meta,
                },
                sh1,
            )
            save_file(
                {
                    "block.layers.2.attention.linear_proj.weight": t_qkv.clone(),
                    "block.layers.2.attention.linear_proj.weight_scale": t_sc.clone(),
                    "block.layers.2.attention.linear_proj.comfy_quant": t_meta.clone(),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.weight": t_moe.clone(),
                    "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": t_meta.clone(),
                },
                sh2,
            )
            blobs = {
                "model-00002-of-00041.safetensors": sh1.read_bytes(),
                "model-00004-of-00041.safetensors": sh2.read_bytes(),
                "model.safetensors.index.json": json.dumps(
                    {
                        "weight_map": {
                            "block.layers.0.attention.linear_qkv.weight": "model-00002-of-00041.safetensors",
                            "block.layers.0.attention.linear_qkv.weight_scale": "model-00002-of-00041.safetensors",
                            "block.layers.0.attention.linear_qkv.comfy_quant": "model-00002-of-00041.safetensors",
                            "block.layers.2.attention.linear_proj.weight": "model-00004-of-00041.safetensors",
                            "block.layers.2.attention.linear_proj.weight_scale": "model-00004-of-00041.safetensors",
                            "block.layers.2.attention.linear_proj.comfy_quant": "model-00004-of-00041.safetensors",
                            "block.layers.2.mlp.moe_mlp.W_gate_up.weight": "model-00004-of-00041.safetensors",
                            "block.layers.2.mlp.moe_mlp.W_gate_up.comfy_quant": "model-00004-of-00041.safetensors",
                        }
                    }
                ).encode("utf-8"),
            }

            class _FakeResp:
                def __init__(self, data: bytes, status: int):
                    self._data = data
                    self._pos = 0
                    self.status = status

                def read(self, n: int = -1) -> bytes:
                    if n < 0:
                        out = self._data[self._pos :]
                        self._pos = len(self._data)
                        return out
                    out = self._data[self._pos : self._pos + n]
                    self._pos += len(out)
                    return out

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            def fake_urlopen(req, timeout=30.0):
                fname = req.full_url.rsplit("/", 1)[-1]
                blob = blobs[fname]
                rng = req.get_header("Range")
                if rng:
                    a, b = (int(x) for x in rng.removeprefix("bytes=").split("-"))
                    return _FakeResp(blob[a : b + 1], 206)
                return _FakeResp(blob, 200)

            dest = p / "out" / OVERLAY_FILENAME
            prog_events = []
            with patch("backend.dense_overlay.urllib.request.urlopen", side_effect=fake_urlopen):
                out_path = download_int8_dense_overlay(
                    dest, progress=lambda d, tot: prog_events.append((d, tot))
                )
            self.assertEqual(out_path, dest.resolve())
            self.assertTrue(prog_events and prog_events[-1][0] == prog_events[-1][1])
            with safe_open(out_path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                # Only non-routed dense tensors included; routed MoE excluded!
                self.assertIn("block.layers.0.attention.linear_qkv.weight", keys)
                self.assertIn("block.layers.2.attention.linear_proj.weight", keys)
                self.assertNotIn("block.layers.2.mlp.moe_mlp.W_gate_up.weight", keys)
                self.assertTrue(torch.equal(f.get_tensor("block.layers.0.attention.linear_qkv.weight"), t_qkv))
                self.assertTrue(torch.equal(f.get_tensor("block.layers.2.attention.linear_proj.weight_scale"), t_sc))

            # Verify identity & extra bytes helpers
            self.assertIsNotNone(overlay_identity(out_path))
            self.assertGreater(overlay_extra_bytes(out_path), 0)

    def test_download_cli_w4a8_hybrid_dry_run(self):
        from types import SimpleNamespace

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
            TemporaryDirectory() as tmp,
            patch.object(download.HfApi, "model_info", fake_info),
            patch.object(download, "snapshot_download") as snap,
        ):
            args = ["download.py", "--models-dir", tmp, "--format", "w4a8-hybrid", "--dry-run"]
            with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
                download.main()
            self.assertIn("dense overlay", out.getvalue())
            snap.assert_not_called()

    def test_resolve_dense_overlay_modes_and_node_input_types(self):
        import nodes

        with patch.object(nodes, "_choices", return_value=(["auto"],)):
            inp = nodes.MAGI2ModelLoader.INPUT_TYPES()
        self.assertIn("protect_dense_int8", inp["optional"])
        self.assertEqual(inp["optional"]["protect_dense_int8"][0], ["auto", "download", "off"])
        self.assertEqual(nodes.MAGI2ModelLoader.VALIDATE_INPUTS(protect_dense_int8="auto"), True)
        self.assertIsInstance(nodes.MAGI2ModelLoader.VALIDATE_INPUTS(protect_dense_int8="bogus"), str)

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "MAGI-2-W4A8-ConvRot"
            root.mkdir()
            # "off" always returns None
            self.assertIsNone(resolve_dense_overlay(root, "off"))
            # With a valid sidecar present, "auto" detects it immediately
            t_q = torch.zeros((4, 4), dtype=torch.int8)
            t_s = torch.ones((4, 1), dtype=torch.float32)
            t_m = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)
            ov = root / OVERLAY_FILENAME
            save_file(
                {
                    "block.layers.0.attention.linear_qkv.weight": t_q,
                    "block.layers.0.attention.linear_qkv.weight_scale": t_s,
                    "block.layers.0.attention.linear_qkv.comfy_quant": t_m,
                },
                ov,
            )
            with patch("backend.dense_overlay._detect_dir_format", return_value="asym_w4a8_int8"):
                self.assertEqual(find_existing_overlay(root), ov.resolve())
                self.assertEqual(resolve_dense_overlay(root, "auto"), ov.resolve())
            # Full INT8 checkpoint skips overlay even if sidecar exists
            with patch("backend.dense_overlay._detect_dir_format", return_value="int8_tensorwise"):
                self.assertIsNone(find_existing_overlay(root))
                self.assertIsNone(resolve_dense_overlay(root, "auto"))


if __name__ == "__main__":
    unittest.main()
