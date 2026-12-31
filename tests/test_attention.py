"""Run directly with Python; no Comfy or third-party test runner needed."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

spec = importlib.util.spec_from_file_location("attention", Path(__file__).resolve().parents[1] / "backend" / "attention.py")
attn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attn)


def reference(q, k, v, sinks, valid):
    """Explicit sink column with zero value, for small inputs only."""
    ratio = q.shape[1] // k.shape[1]
    qh = q[:valid].float().transpose(0, 1)
    kh, vh = (x[:valid].float().transpose(0, 1).repeat_interleave(ratio, 0) for x in (k, v))
    scores = (qh @ kh.transpose(1, 2)) * q.shape[-1]**-0.5
    probs = torch.cat((scores, sinks[:, None, None].expand(-1, valid, 1)), -1).softmax(-1)
    result = torch.zeros_like(q)
    result[:valid] = (probs[..., :-1] @ vh).transpose(0, 1)
    return result


class AttentionTests(unittest.TestCase):
    def check_attention(self, device, dtype):
        torch.manual_seed(19)
        for heads, kv_heads, dim in [(64, 8, 128), (2, 2, 5), (8, 1, 16)]:
            # Like QKV projections, these views have non-contiguous strides.
            t = torch.randn(19, heads + 2 * kv_heads, dim, device=device, dtype=dtype)
            t[17:] = float("nan")
            q, k, v = t.split([heads, kv_heads, kv_heads], dim=1)
            sinks = torch.linspace(-10, 15, heads, device=device)
            expected = reference(q, k, v, sinks, 17)
            atol = {torch.float32: 1e-5, torch.float16: 0.002, torch.bfloat16: 0.016}[dtype]
            with patch.object(attn, "_FUSED_ELEMENTS", 5 * dim * heads):
                out = attn.attention_with_sinks(q, k, v, sinks, 17)
            torch.testing.assert_close(out, expected, rtol=atol, atol=atol)
            self.assertTrue(out.is_contiguous())
            self.assertEqual(torch.count_nonzero(out[17:]).item(), 0)
            for force_tiled in (False, True):
                scratch = q.contiguous()
                with patch.object(attn, "_FUSED_ELEMENTS", 5 * dim * heads), \
                     patch.object(attn, "_fused", wraps=attn._fused) as fused, \
                     patch.object(attn, "_QUERY_ROWS", 35), patch.object(attn, "_KEY_ROWS", 5):
                    if force_tiled:
                        fused.return_value = False
                    reused = attn.attention_with_sinks(scratch, k, v, sinks, 17, reuse_query=True)
                self.assertIs(reused, scratch)
                torch.testing.assert_close(reused, expected, rtol=atol, atol=atol)
                self.assertEqual(torch.count_nonzero(reused[17:]).item(), 0)
            with patch.object(attn, "_fused", return_value=False), \
                 patch.object(attn, "_QUERY_ROWS", 35), patch.object(attn, "_KEY_ROWS", 5):
                tiled = attn.attention_with_sinks(q, k, v, sinks, 17)
            torch.testing.assert_close(tiled, expected, rtol=atol, atol=atol)

    def test_cpu(self):
        for dtype in (torch.float32, torch.bfloat16):
            self.check_attention("cpu", dtype)

    def test_partial_fused_failure_preserves_completed_rows(self):
        torch.manual_seed(81)
        q = torch.randn(13, 4, 8)
        k, v = torch.randn(2, 13, 2, 8)
        sinks = torch.randn(4)
        expected = reference(q, k, v, sinks, len(q))

        def partial(query, key, value):
            if query.shape[2] < 5:
                raise RuntimeError("unsupported tail")
            ratio = query.shape[1] // key.shape[1]
            scores = query @ key.repeat_interleave(ratio, 1).transpose(-2, -1) / 8**.5
            return scores.softmax(-1) @ value.repeat_interleave(ratio, 1), scores.logsumexp(-1)

        for grouped in (False, True):
            scratch = q.clone()
            with patch.object(attn, "_FUSED_ELEMENTS", 5 * 8 * (4 if grouped else 2)):
                self.assertTrue(attn._fused(scratch, k, v, sinks, scratch, partial, grouped=grouped))
            torch.testing.assert_close(scratch, expected)

    def test_query_reuse_is_opt_in_and_requires_private_storage(self):
        q, k, v = torch.randn(3, 10, 4, 8)
        saved = q.clone()
        sinks = torch.randn(4)
        for reuse in (True, False):
            result = attn.attention_with_sinks(q, k, v, sinks, 9, reuse_query=reuse)
            self.assertIsNot(result, q)
            torch.testing.assert_close(result, reference(q, k, v, sinks, 9))
            torch.testing.assert_close(q, saved)
        standalone = saved.clone()
        result = attn.attention_with_sinks(standalone, k, v, sinks, 9)
        self.assertIsNot(result, standalone)
        torch.testing.assert_close(standalone, saved)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        for dtype in (torch.float16, torch.bfloat16):
            self.check_attention("cuda", dtype)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_ck_int8_sink(self):
        try:
            import comfy_kitchen as ck
        except ImportError:
            self.skipTest("comfy-kitchen is not installed")
        if not ck.int8_attention_is_available(torch.device("cuda")):
            self.skipTest("comfy-kitchen CUDA INT8 attention is unavailable")
        torch.manual_seed(19)
        valid, heads, kv_heads, dim = 257, 8, 2, 128
        q = torch.randn(valid, heads, dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(valid, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(valid, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
        sinks = torch.linspace(-10, 15, heads, device="cuda")
        expected = reference(q, k, v, sinks, valid)
        with patch.object(attn, "_ck_int8", wraps=attn._ck_int8) as ck_call, \
                attn.attention_backend_override("ck"):
            out = attn.attention_with_sinks(q, k, v, sinks, valid)
        self.assertTrue(ck_call.called)
        torch.testing.assert_close(out, expected, rtol=0.03, atol=0.03)

    def test_sol_config_validation_and_r2v_guard(self):
        config = attn.SolAttentionConfig(tau=1.3, extra_tokens=256, min_tokens=12288,
                                         keep_audio_text=True)
        self.assertIs(attn.normalize_sol_config(None), None)
        self.assertEqual(attn.normalize_sol_config(config), config)
        guarded = attn.normalize_sol_config(config, has_references=True)
        self.assertTrue(config.keep_audio_text)
        self.assertFalse(guarded.keep_audio_text)
        self.assertEqual((guarded.tau, guarded.extra_tokens, guarded.min_tokens),
                         (1.3, 256, 12288))
        self.assertIsNone(attn.normalize_sol_config(attn.SolAttentionConfig(tau=5.0)))
        self.assertIsNone(attn.normalize_sol_config(attn.SolAttentionConfig(extra_tokens=32)))
        self.assertIsNone(attn.normalize_sol_config(attn.SolAttentionConfig(min_tokens=-1)))
        from_dict = attn.normalize_sol_config(
            {"tau": 1.0, "extra_tokens": 64, "min_tokens": 0, "keep_audio_text": True}
        )
        self.assertEqual((from_dict.tau, from_dict.extra_tokens, from_dict.min_tokens),
                         (1.0, 64, 0))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_sol_attention_gqa_and_sink(self):
        try:
            import comfy_kitchen as ck
        except ImportError:
            self.skipTest("comfy-kitchen is not installed")
        if not ck.sol_attn_is_available(torch.device("cuda"), 128):
            self.skipTest("comfy-kitchen Sol-Attn kernel is unavailable")
        config = attn.SolAttentionConfig(tau=1.3, extra_tokens=0, min_tokens=0,
                                         keep_audio_text=False)
        # 128 rows makes both key blocks exact through the kernel's diagonal band,
        # so the sparse kernel must agree with the exact sink reference. 65 rows
        # additionally exercises padding a partial key block plus the sink block.
        for valid in (65, 128):
            with self.subTest(valid=valid):
                torch.manual_seed(19 + valid)
                q = torch.randn(valid, 8, 128, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(valid, 1, 128, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(valid, 1, 128, device="cuda", dtype=torch.bfloat16)
                sinks = torch.linspace(-2, 2, 8, device="cuda", dtype=torch.float32)
                expected = reference(q, k, v, sinks, valid)
                with attn.sol_attention_override(config):
                    out = attn.attention_with_sinks(q, k, v, sinks, valid)
                torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02)

    def test_sink_and_padding(self):
        q = torch.zeros(4, 2, 4)
        k = torch.zeros(4, 1, 4)
        v = torch.ones_like(k)
        sinks = torch.tensor([1000., -1000.])
        for valid in (0, 1, 4):
            expected = reference(q, k, v, sinks, valid)
            torch.testing.assert_close(attn.attention_with_sinks(q, k, v, sinks, valid), expected)
        with self.assertRaises(ValueError):
            attn.attention_with_sinks(q, k, v, sinks, 5)


if __name__ == "__main__":
    unittest.main()
