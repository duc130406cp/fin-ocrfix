"""Unit tests cho src/dsc.py trên mô hình nhỏ ngẫu nhiên, CPU, fp32."""

from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = HAS_TORCH and importlib.util.find_spec("transformers") is not None

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    import dsc
    from dsc import (
        DYNAMIC,
        MATCHED,
        STATIC,
        ConvProjection,
        DynamicShortConv,
        GatedDeltaNetConv,
        added_parameters,
        attach_byt5,
        attach_qwen_gdn,
        detach,
        dsc_parameters,
        expected_added_parameters,
    )


def _has_qwen35() -> bool:
    if not HAS_TRANSFORMERS:
        return False
    try:
        from transformers import Qwen3_5TextConfig  # noqa: F401
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: F401
    except ImportError:
        return False
    return True


HAS_QWEN35 = _has_qwen35()


def _max_diff(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


def _randomize(model, scale: float = 0.1, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in dsc_parameters(model):
            param.add_(torch.randn(param.shape, generator=generator) * scale)


def _reference_conv(conv, x, h):
    """Công thức trực tiếp y_t = Σ_j (S_j + (A h_t) U_j) ⊙ x_{t+o_j}, x ngoài biên bằng 0."""
    batch, steps, _ = h.shape
    out = torch.zeros(batch, steps, conv.channels)
    for t in range(steps):
        z = h[:, t] @ conv.A.t() if conv.A is not None else None
        for j, offset in enumerate(conv.offsets):
            source = t + offset
            if not 0 <= source < steps:
                continue
            kernel = conv.S[j].expand(batch, -1)
            if conv.mode == DYNAMIC:
                kernel = kernel + z @ conv.U[:, j]
            out[:, t] += kernel * x[:, source]
            if conv.mode == MATCHED:
                out[:, t] += (h[:, source] @ conv.A.t()) @ conv.U[:, j]
    return out


def _tiny_t5_config(**overrides):
    from transformers import T5Config

    options = dict(
        vocab_size=384,
        d_model=96,
        d_kv=16,
        d_ff=128,
        num_layers=3,
        num_decoder_layers=2,
        num_heads=4,
        feed_forward_proj="gated-gelu",
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    options.update(overrides)
    config = T5Config(**options)
    config._attn_implementation = "eager"
    return config


def _byt5_small_config():
    from transformers import T5Config

    return T5Config(
        vocab_size=384,
        d_model=1472,
        d_kv=64,
        d_ff=3584,
        num_layers=12,
        num_decoder_layers=4,
        num_heads=6,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
    )


def _qwen_config(**overrides):
    from transformers import Qwen3_5TextConfig

    options = dict(
        vocab_size=300,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        pad_token_id=None,
        eos_token_id=1,
        bos_token_id=2,
    )
    options.update(overrides)
    config = Qwen3_5TextConfig(**options)
    config._attn_implementation = "eager"
    return config


def _qwen08_config():
    return _qwen_config(
        vocab_size=248320,
        hidden_size=1024,
        intermediate_size=3584,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        layer_types=["linear_attention"] * 3 * 6 + ["full_attention"] * 6,
    )


@unittest.skipUnless(HAS_TORCH, "cần torch")
class ConvModuleTest(unittest.TestCase):
    def _module(self, mode, *, causal, window, seed=0):
        torch.manual_seed(seed)
        conv = DynamicShortConv(12, 8, window, causal=causal, rank=4, mode=mode)
        with torch.no_grad():
            conv.S.normal_()
            if conv.U is not None:
                conv.U.normal_()
                conv.A.normal_()
        return conv

    def test_offsets(self):
        self.assertEqual(dsc.conv_offsets(4, True), (0, -1, -2, -3))
        self.assertEqual(dsc.conv_offsets(5, False), (-2, -1, 0, 1, 2))
        with self.assertRaises(ValueError):
            dsc.conv_offsets(0, True)

    def test_matches_direct_formula(self):
        for mode in (DYNAMIC, STATIC, MATCHED):
            for causal, window in ((True, 4), (False, 5)):
                with self.subTest(mode=mode, causal=causal):
                    conv = self._module(mode, causal=causal, window=window)
                    x, h = torch.randn(2, 9, 8), torch.randn(2, 9, 12)
                    with torch.no_grad():
                        torch.testing.assert_close(
                            conv(x, h), _reference_conv(conv, x, h), rtol=1e-5, atol=1e-4
                        )

    def test_parameter_shapes_per_mode(self):
        static = DynamicShortConv(12, 8, 5, causal=False, mode=STATIC)
        self.assertEqual([n for n, _ in static.named_parameters()], ["S"])
        matched = DynamicShortConv(12, 8, 5, causal=False, rank=4, mode=MATCHED)
        dynamic = DynamicShortConv(12, 8, 5, causal=False, rank=4, mode=DYNAMIC)
        shapes = {n: tuple(p.shape) for n, p in dynamic.named_parameters()}
        self.assertEqual(shapes, {"S": (5, 8), "A": (4, 12), "U": (4, 5, 8)})
        self.assertEqual(shapes, {n: tuple(p.shape) for n, p in matched.named_parameters()})
        self.assertEqual(float(dynamic.U.abs().sum()), 0.0)
        self.assertAlmostEqual(float(DynamicShortConv(1472, 384, 5, causal=False).A.std()), 0.02, 2)

    def test_causal_window_four_ignores_future(self):
        for mode in (DYNAMIC, STATIC):
            conv = self._module(mode, causal=True, window=4)
            x, h = torch.randn(1, 10, 8), torch.randn(1, 10, 12)
            with torch.no_grad():
                base = conv(x, h)
                for t in range(10):
                    x2, h2 = x.clone(), h.clone()
                    x2[:, t + 1:] += 5.0
                    h2[:, t + 1:] += 5.0
                    self.assertLess(_max_diff(conv(x2, h2)[:, : t + 1], base[:, : t + 1]), 1e-6)
                    if t >= 4:
                        x3 = x.clone()
                        x3[:, t - 4] += 5.0
                        self.assertLess(_max_diff(conv(x3, h)[:, t], base[:, t]), 1e-6)
                    x4 = x.clone()
                    x4[:, max(t - 3, 0)] += 5.0
                    self.assertGreater(_max_diff(conv(x4, h)[:, t], base[:, t]), 1e-3)

    def test_centered_window_reach(self):
        conv = self._module(DYNAMIC, causal=False, window=5)
        x, h = torch.randn(1, 11, 8), torch.randn(1, 11, 12)
        with torch.no_grad():
            base = conv(x, h)
            for delta, expect_change in ((3, False), (-3, False), (2, True), (-2, True)):
                x2 = x.clone()
                x2[:, 5 + delta] += 5.0
                changed = _max_diff(conv(x2, h)[:, 5], base[:, 5]) > 1e-4
                self.assertEqual(changed, expect_change, delta)

    def test_mask_blocks_padded_positions(self):
        for mode in (DYNAMIC, STATIC, MATCHED):
            with self.subTest(mode=mode):
                conv = self._module(mode, causal=False, window=5)
                x, h = torch.randn(1, 9, 8), torch.randn(1, 9, 12)
                mask = torch.ones(1, 9)
                mask[:, 6:] = 0
                x2, h2 = x.clone(), h.clone()
                x2[:, 6:] = torch.randn(1, 3, 8) * 10
                h2[:, 6:] = torch.randn(1, 3, 12) * 10
                with torch.no_grad():
                    a = conv(x, h, mask)[:, :6]
                    b = conv(x2, h2, mask)[:, :6]
                    unmasked = conv(x2, h2)[:, :6]
                self.assertLess(_max_diff(a, b), 1e-6)
                self.assertGreater(_max_diff(a, unmasked), 1e-3)

    def test_cached_prefix_equals_full_sequence(self):
        conv = self._module(DYNAMIC, causal=True, window=4)
        x, h = torch.randn(2, 10, 8), torch.randn(2, 10, 12)
        with torch.no_grad():
            full = conv(x, h)
            for t in range(10):
                window = x[:, max(t - 3, 0): t + 1]
                step = conv(window, h[:, t: t + 1])
                self.assertLess(_max_diff(step, full[:, t: t + 1]), 1e-5)
        with self.assertRaises(ValueError):
            self._module(DYNAMIC, causal=False, window=5)(x, h[:, 1:])

    def test_static_init_matches_depthwise_conv1d(self):
        torch.manual_seed(0)
        conv1d = torch.nn.Conv1d(8, 8, 4, groups=8, bias=False, padding=3)
        static = conv1d.weight.detach().squeeze(1).flip(-1).t()
        conv = DynamicShortConv(12, 8, 4, causal=True, rank=4, static_init=static)
        x, h = torch.randn(2, 7, 8), torch.randn(2, 7, 12)
        with torch.no_grad():
            expected = F.conv1d(x.transpose(1, 2), conv1d.weight, padding=3, groups=8)[..., :7]
            self.assertLess(_max_diff(conv(x, h), expected.transpose(1, 2)), 1e-6)

    def test_statistics(self):
        conv = self._module(DYNAMIC, causal=False, window=5)
        conv.stats = {}
        with torch.no_grad():
            conv(torch.randn(2, 6, 8), torch.randn(2, 6, 12), torch.ones(2, 6))
        summary = conv.summary()
        self.assertEqual(summary["positions"], 12.0)
        for key in ("output_to_input", "low_rank_to_static", "filter_variance"):
            self.assertGreater(summary[key], 0.0)

    def test_statistics_match_direct_computation(self):
        conv = self._module(DYNAMIC, causal=False, window=5)
        x, h = torch.randn(2, 6, 8), torch.randn(2, 6, 12)
        mask = torch.ones(2, 6)
        mask[1, 4:] = 0
        conv.stats = {}
        with torch.no_grad():
            out = conv(x, h, mask)
        summary = conv.summary()
        real = mask.bool()
        with torch.no_grad():
            low = ((h @ conv.A.t()) @ conv.U.reshape(4, -1)).view(2, 6, 5, 8)[real]
        self.assertEqual(summary["positions"], 10.0)
        self.assertAlmostEqual(
            summary["output_to_input"], float(out[real].norm() / x[real].norm()), places=5
        )
        self.assertAlmostEqual(
            summary["low_rank_to_static"],
            float(low.square().sum(dim=(1, 2)).mean().sqrt() / conv.S.norm()),
            places=5,
        )
        self.assertAlmostEqual(
            summary["filter_variance"], float(low.var(dim=0, unbiased=False).mean()), places=4
        )
        matched = self._module(MATCHED, causal=False, window=5)
        matched.stats = {}
        with torch.no_grad():
            matched(x, h, mask)
        self.assertIsNone(matched.summary()["filter_variance"])
        self.assertIsNotNone(matched.summary()["low_rank_to_static"])

    def test_matched_rejects_cached_prefix(self):
        conv = self._module(MATCHED, causal=True, window=4)
        with self.assertRaises(ValueError):
            conv(torch.randn(1, 5, 8), torch.randn(1, 2, 12))


@unittest.skipUnless(HAS_TRANSFORMERS, "cần transformers")
class ByT5AttachTest(unittest.TestCase):
    ARMS = ("A1", "A1-pm", "A2", "A1-mlp")

    @classmethod
    def setUpClass(cls):
        from transformers import T5EncoderModel, T5ForConditionalGeneration

        torch.manual_seed(0)
        cls.base = T5ForConditionalGeneration(_tiny_t5_config()).eval()
        torch.manual_seed(0)
        cls.encoder_base = T5EncoderModel(_tiny_t5_config()).eval()
        generator = torch.Generator().manual_seed(1)
        cls.src = torch.randint(3, 384, (2, 11), generator=generator)
        cls.mask = torch.ones_like(cls.src)
        cls.mask[1, 8:] = 0
        cls.src[1, 8:] = 0
        cls.labels = torch.randint(3, 384, (2, 7), generator=generator)

    def _logits(self, model, src=None, mask=None):
        src = self.src if src is None else src
        mask = self.mask if mask is None else mask
        with torch.no_grad():
            return model(input_ids=src, attention_mask=mask, labels=self.labels).logits

    def test_step_zero_equivalence(self):
        reference = self._logits(self.base)
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                model = copy.deepcopy(self.base)
                info = attach_byt5(model, arm)
                self.assertEqual(info.layers, 3)
                self.assertLess(_max_diff(self._logits(model), reference), 1e-5)

    def test_encoder_model_equivalence(self):
        model = copy.deepcopy(self.encoder_base)
        attach_byt5(model, "A2")
        with torch.no_grad():
            a = self.encoder_base(input_ids=self.src, attention_mask=self.mask).last_hidden_state
            b = model(input_ids=self.src, attention_mask=self.mask).last_hidden_state
        self.assertLess(_max_diff(a, b), 1e-5)
        self.assertIsInstance(model.encoder.block[0].layer[0].SelfAttention.q, ConvProjection)

    def test_only_encoder_self_attention_is_wrapped(self):
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2")
        wrapped = [n for n, m in model.named_modules() if isinstance(m, ConvProjection)]
        self.assertEqual(len(wrapped), 3 * 3)
        self.assertTrue(all(n.startswith("encoder.") and ".SelfAttention." in n for n in wrapped))

    def test_padding_does_not_leak(self):
        other = self.src.clone()
        other[1, 8:] = torch.tensor([200, 17, 301])
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                model = copy.deepcopy(self.base)
                attach_byt5(model, arm)
                _randomize(model)
                a = self._logits(model)[1]
                b = self._logits(model, src=other)[1]
                self.assertLess(_max_diff(a, b), 1e-5)
                with torch.no_grad():
                    short = model(
                        input_ids=self.src[1:, :8],
                        attention_mask=self.mask[1:, :8],
                        labels=self.labels[1:],
                    ).logits
                self.assertLess(_max_diff(short[0], a), 1e-4)

    def test_gradient_checkpointing_keeps_mask(self):
        from transformers import T5ForConditionalGeneration

        torch.manual_seed(0)
        model = T5ForConditionalGeneration(_tiny_t5_config(dropout_rate=0.0))
        attach_byt5(model, "A2")
        _randomize(model)
        model.train()

        def gradients(m):
            m.zero_grad()
            m(input_ids=self.src, attention_mask=self.mask, labels=self.labels).loss.backward()
            return [p.grad.clone() for p in dsc_parameters(m)]

        reference = gradients(model)
        checkpointed = copy.deepcopy(model)
        enable = getattr(checkpointed, "activation_checkpointing_enable", None)
        if enable is None:
            checkpointed.gradient_checkpointing_enable()
        else:
            enable()
        for a, b in zip(reference, gradients(checkpointed)):
            self.assertLess(_max_diff(a, b), 1e-5)

    def test_stack_attach_and_dispatch(self):
        model = copy.deepcopy(self.base)
        info = dsc.attach(model.encoder, "A2")
        self.assertEqual((info.layers, info.modules), (3, 9))
        with torch.no_grad():
            a = self.base.encoder(input_ids=self.src, attention_mask=self.mask).last_hidden_state
            b = model.encoder(input_ids=self.src, attention_mask=self.mask).last_hidden_state
        self.assertLess(_max_diff(a, b), 1e-5)
        with self.assertRaises(TypeError):
            attach_byt5(model.decoder, "A2")
        with self.assertRaises(ValueError):
            dsc.attach(copy.deepcopy(self.base), "B9")

    def test_non_gated_feed_forward_mlp_arm(self):
        from transformers import T5ForConditionalGeneration

        config = _tiny_t5_config(feed_forward_proj="relu")
        torch.manual_seed(0)
        base = T5ForConditionalGeneration(config).eval()
        model = copy.deepcopy(base)
        info = attach_byt5(model, "A1-mlp")
        self.assertEqual(info.added_parameters, expected_added_parameters(config, "A1-mlp"))
        self.assertLess(_max_diff(self._logits(model), self._logits(base)), 1e-5)
        _randomize(model)
        self.assertGreater(_max_diff(self._logits(model), self._logits(base)), 1e-4)

    def test_padding_sensitivity_without_mask(self):
        other = self.src.clone()
        other[1, 8:] = torch.tensor([200, 17, 301])
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2")
        _randomize(model)
        ones = torch.ones_like(self.mask)
        self.assertGreater(
            _max_diff(self._logits(model, mask=ones)[1], self._logits(model, src=other, mask=ones)[1]),
            1e-3,
        )

    def test_gradients_reach_u_and_s(self):
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2")
        model.train()
        loss = model(input_ids=self.src, attention_mask=self.mask, labels=self.labels).loss
        loss.backward()
        convs = [m.conv for m in model.modules() if isinstance(m, ConvProjection)]
        for conv in convs:
            self.assertGreater(float(conv.U.grad.abs().max()), 0.0)
            self.assertGreater(float(conv.S.grad.abs().max()), 0.0)
            self.assertEqual(float(conv.A.grad.abs().max()), 0.0)
        optimizer = torch.optim.SGD(dsc_parameters(model), lr=0.1)
        optimizer.step()
        optimizer.zero_grad()
        model(input_ids=self.src, attention_mask=self.mask, labels=self.labels).loss.backward()
        self.assertTrue(all(float(c.A.grad.abs().max()) > 0.0 for c in convs))

    def test_adafactor_growth(self):
        try:
            from transformers.optimization import Adafactor
        except ImportError:
            self.skipTest("cần Adafactor của transformers")
        from transformers import T5ForConditionalGeneration

        torch.manual_seed(0)
        model = T5ForConditionalGeneration(_tiny_t5_config(dropout_rate=0.0))
        attach_byt5(model, "A2")
        model.train()
        optimizer = Adafactor(
            model.parameters(),
            lr=1e-3,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
        for _ in range(20):
            model(input_ids=self.src, attention_mask=self.mask, labels=self.labels).loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        growth = dsc.weight_growth(model)
        self.assertEqual(len(growth), 9)
        for row in growth.values():
            self.assertGreater(row["U"], 1e-3)
            self.assertGreater(row["S"], 1e-3)

    def test_parameter_counts(self):
        config = self.base.config
        counts = {}
        for arm in ("A0",) + self.ARMS:
            model = copy.deepcopy(self.base)
            info = attach_byt5(model, arm)
            counts[arm] = added_parameters(model)
            self.assertEqual(info.added_parameters, counts[arm])
            self.assertEqual(counts[arm], expected_added_parameters(config, arm))
        self.assertEqual(counts["A0"], 0)
        self.assertEqual(counts["A1"], 3 * 3 * 5 * 64)
        self.assertEqual(counts["A1-pm"], counts["A2"])
        self.assertLess(abs(counts["A1-mlp"] - counts["A2"]) / counts["A2"], 0.05)

    def test_byt5_small_counts(self):
        from transformers import T5ForConditionalGeneration

        config = _byt5_small_config()
        self.assertEqual(expected_added_parameters(config, "A1"), 69_120)
        self.assertEqual(expected_added_parameters(config, "A2"), 2_022_912)
        self.assertEqual(expected_added_parameters(config, "A1-pm"), 2_022_912)
        mlp = expected_added_parameters(config, "A1-mlp")
        self.assertLess(abs(mlp - 2_022_912) / 2_022_912, 0.01)
        with torch.device("meta"):
            model = T5ForConditionalGeneration(config)
        self.assertEqual(attach_byt5(model, "A2").added_parameters, 2_022_912)

    def test_detach_restores_original(self):
        reference = self._logits(self.base)
        keys = set(self.base.state_dict())
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                model = copy.deepcopy(self.base)
                attach_byt5(model, arm)
                _randomize(model)
                self.assertGreater(_max_diff(self._logits(model), reference), 1e-4)
                detach(model)
                self.assertIsNone(dsc.attachment(model))
                self.assertEqual(set(model.state_dict()), keys)
                self.assertEqual(_max_diff(self._logits(model), reference), 0.0)
                attach_byt5(model, arm)

    def test_deepcopy_keeps_masking(self):
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2")
        _randomize(model)
        clone = copy.deepcopy(model)
        other = self.src.clone()
        other[1, 8:] = torch.tensor([200, 17, 301])
        self.assertLess(_max_diff(self._logits(clone)[1], self._logits(clone, src=other)[1]), 1e-5)
        self.assertEqual(_max_diff(self._logits(clone), self._logits(model)), 0.0)

    def test_state_dict_roundtrip_and_errors(self):
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2", seed=3)
        _randomize(model)
        state = dsc.dsc_state_dict(model)
        fresh = copy.deepcopy(self.base)
        attach_byt5(fresh, "A2", seed=4)
        dsc.load_dsc_state_dict(fresh, state)
        self.assertEqual(_max_diff(self._logits(fresh), self._logits(model)), 0.0)
        with self.assertRaises(RuntimeError):
            attach_byt5(fresh, "A1")
        with self.assertRaises(ValueError):
            attach_byt5(copy.deepcopy(self.base), "B2")
        wrong = copy.deepcopy(self.base)
        attach_byt5(wrong, "A1")
        with self.assertRaises(KeyError):
            dsc.load_dsc_state_dict(wrong, state)

    def test_same_seed_shares_generator_init(self):
        a, b = copy.deepcopy(self.base), copy.deepcopy(self.base)
        attach_byt5(a, "A2", seed=7)
        attach_byt5(b, "A1-pm", seed=7)
        for pa, pb in zip(dsc_parameters(a), dsc_parameters(b)):
            self.assertTrue(torch.equal(pa, pb))

    def test_rejects_4d_mask_and_mismatched_mask(self):
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2")
        with self.assertRaises(ValueError):
            model.encoder(input_ids=self.src, attention_mask=self.mask[:, None, None, :])
        proj = model.encoder.block[0].layer[0].SelfAttention.q
        proj.source.mask = torch.ones(2, 3)
        with self.assertRaises(ValueError):
            proj(torch.randn(2, 11, 96))

    def test_statistics_and_describe(self):
        model = copy.deepcopy(self.base)
        attach_byt5(model, "A2")
        with dsc.recording_statistics(model) as stats:
            self._logits(model)
        self.assertEqual(len(stats), 9)
        first = next(iter(stats.values()))
        self.assertEqual(first["output_to_input"], 0.0)
        self.assertEqual(first["positions"], 19.0)
        self.assertIsNone(first["low_rank_to_static"])
        info = dsc.describe(model)
        self.assertEqual((info["arm"], info["window"], info["rank"]), ("A2", 5, 16))
        self.assertEqual(dsc.describe(self.base), {"arm": "none"})


@unittest.skipUnless(HAS_QWEN35, "cần transformers có Qwen3.5")
class QwenGatedDeltaNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        torch.manual_seed(0)
        cls.base = Qwen3_5ForCausalLM(_qwen_config()).eval()
        with torch.no_grad():
            for name, param in cls.base.named_parameters():
                if "conv1d" in name:
                    param.copy_(torch.randn_like(param) * 0.5)
        cls.ids = torch.randint(3, 300, (2, 13), generator=torch.Generator().manual_seed(1))

    def _attached(self, randomize=False):
        model = copy.deepcopy(self.base)
        info = attach_qwen_gdn(model)
        if randomize:
            _randomize(model)
        return model.eval(), info

    def test_step_zero_equivalence(self):
        model, info = self._attached()
        self.assertEqual(info.layers, 3)
        self.assertEqual(info.window, 4)
        with torch.no_grad():
            diff = _max_diff(self.base(self.ids).logits, model(self.ids).logits)
        self.assertLess(diff, 1e-5)
        shims = [m for m in model.modules() if isinstance(m, GatedDeltaNetConv)]
        self.assertEqual(len(shims), 3)
        self.assertFalse(hasattr(shims[0], "weight"))

    def test_gradients_reach_u_and_s(self):
        model, _ = self._attached()
        model.train()
        model(self.ids, labels=self.ids, use_cache=False).loss.backward()
        for shim in (m for m in model.modules() if isinstance(m, GatedDeltaNetConv)):
            self.assertGreater(float(shim.conv.U.grad.abs().max()), 0.0)
            self.assertGreater(float(shim.conv.S.grad.abs().max()), 0.0)

    def test_cached_decoding_matches_full_sequence(self):
        model, _ = self._attached(randomize=True)
        with torch.no_grad():
            full = model(self.ids, use_cache=False).logits
            out = model(self.ids[:, :5], use_cache=True)
            cache = out.cache
            steps = [out.logits]
            for t in range(5, self.ids.shape[1]):
                out = model(self.ids[:, t: t + 1], cache=cache, use_cache=True)
                steps.append(out.logits)
        self.assertLess(_max_diff(full, torch.cat(steps, 1)), 1e-4)
        with torch.no_grad():
            a = model.generate(self.ids[:, :6], max_new_tokens=6, do_sample=False, use_cache=True)
            b = model.generate(self.ids[:, :6], max_new_tokens=6, do_sample=False, use_cache=False)
        self.assertTrue(torch.equal(a, b))

    def test_chunked_prefill_shorter_than_window(self):
        model, _ = self._attached(randomize=True)
        with torch.no_grad():
            full = model(self.ids, use_cache=False).logits
            out = model(self.ids[:, :2], use_cache=True)
            cache = out.cache
            steps = [out.logits]
            out = model(self.ids[:, 2:7], cache=cache, use_cache=True)
            steps.append(out.logits)
            for t in range(7, self.ids.shape[1]):
                out = model(self.ids[:, t: t + 1], cache=cache, use_cache=True)
                steps.append(out.logits)
        self.assertLess(_max_diff(full, torch.cat(steps, 1)), 1e-4)

    def test_rejects_overridden_forward_without_partial_attach(self):
        model = copy.deepcopy(self.base)
        layers = [m for m in model.modules() if dsc._is_gated_deltanet(m)]
        layers[-1].forward = layers[-1].forward
        with self.assertRaises(RuntimeError):
            attach_qwen_gdn(model)
        self.assertFalse(any(isinstance(m, GatedDeltaNetConv) for m in model.modules()))
        self.assertIsNone(dsc.attachment(model))

    def test_left_padding_does_not_leak(self):
        model, _ = self._attached(randomize=True)
        x = self.ids[:1, 3:]
        padded = torch.cat([torch.full((1, 3), 7, dtype=x.dtype), x], 1)
        mask = torch.cat([torch.zeros(1, 3), torch.ones(1, x.shape[1])], 1).long()
        with torch.no_grad():
            reference = model(x, use_cache=False).logits
            logits = model(padded, attention_mask=mask, use_cache=False).logits[:, 3:]
        self.assertLess(_max_diff(reference, logits), 1e-4)

    def test_detach_restores_original(self):
        model, _ = self._attached(randomize=True)
        with torch.no_grad():
            self.assertGreater(_max_diff(model(self.ids).logits, self.base(self.ids).logits), 1e-4)
        detach(model)
        self.assertEqual(set(model.state_dict()), set(self.base.state_dict()))
        self.assertFalse(any(isinstance(m, GatedDeltaNetConv) for m in model.modules()))
        with torch.no_grad():
            self.assertEqual(_max_diff(model(self.ids).logits, self.base(self.ids).logits), 0.0)

    def test_conv_parameters_and_counts(self):
        model, info = self._attached()
        expected = expected_added_parameters(model.config, "B2")
        self.assertEqual(info.added_parameters, expected)
        self.assertEqual(expected, 3 * (64 * 16 + 16 * 4 * 192))
        params = dsc.gdn_conv_parameters(model)
        self.assertEqual(len(params), 3)
        self.assertTrue(all(tuple(p.shape) == (4, 192) for p in params))
        self.assertEqual(len(dsc.gdn_conv_parameters(self.base)), 3)
        with dsc.recording_statistics(model) as stats:
            with torch.no_grad():
                model(self.ids)
        self.assertTrue(all(row["low_rank_to_static"] == 0.0 for row in stats.values()))

    def test_qwen08_gdn_count(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        config = _qwen08_config()
        self.assertEqual(expected_added_parameters(config, "B2"), 7_372_800)
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(config)
        info = attach_qwen_gdn(model)
        self.assertEqual((info.layers, info.added_parameters), (18, 7_372_800))


if __name__ == "__main__":
    unittest.main()
