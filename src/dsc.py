"""Tích chập ngắn động (DSC, Sieberling et al., arXiv:2606.03825) cho encoder seq2seq và Gated DeltaNet."""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

DYNAMIC = "dynamic"
STATIC = "static"
MATCHED = "matched"
MODES = (DYNAMIC, STATIC, MATCHED)

BYT5_ARMS = ("A0", "A1", "A1-pm", "A2", "A1-mlp")
QWEN_ARMS = ("B2",)
ARM_MODES = {"A1": STATIC, "A1-pm": MATCHED, "A2": DYNAMIC, "A1-mlp": STATIC, "B2": DYNAMIC}

DEFAULT_RANK = 16
ENCODER_WINDOW = 5
GENERATOR_STD = 0.02

_ATTACHMENT_ATTR = "_dsc_attachment"


def conv_offsets(window: int, causal: bool) -> tuple[int, ...]:
    """Độ lệch của từng nhánh: nhân quả (0, −1, …, −(W−1)); đối xứng (−⌊W/2⌋, …, W−1−⌊W/2⌋)."""
    if window < 1:
        raise ValueError("window phải ≥ 1")
    if causal:
        return tuple(-k for k in range(window))
    left = window // 2
    return tuple(range(-left, window - left))


def _shift(x: torch.Tensor, offset: int) -> torch.Tensor:
    """x[:, t + offset] theo trục thời gian (trục 1), ngoài biên là 0."""
    if offset == 0:
        return x
    length = x.shape[1]
    if offset < 0:
        return F.pad(x, (0, 0, -offset, 0))[:, :length]
    return F.pad(x, (0, 0, 0, offset))[:, offset:]


class DynamicShortConv(nn.Module):
    """Tính tích chập theo kênh với bộ lọc sinh từ trạng thái ẩn, hỗ trợ mặt nạ và ngữ cảnh đã lưu."""

    def __init__(
        self,
        in_features: int,
        channels: int,
        window: int,
        *,
        causal: bool,
        rank: int = DEFAULT_RANK,
        mode: str = DYNAMIC,
        static_init: torch.Tensor | None = None,
        generator_std: float = GENERATOR_STD,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode phải thuộc {MODES}")
        self.in_features = in_features
        self.channels = channels
        self.window = window
        self.causal = causal
        self.rank = rank
        self.mode = mode
        self.offsets = conv_offsets(window, causal)
        if static_init is None:
            static = torch.zeros(window, channels, dtype=torch.float32)
        else:
            if tuple(static_init.shape) != (window, channels):
                raise ValueError(f"static_init phải có dạng ({window}, {channels})")
            static = static_init.detach().to(dtype=torch.float32).clone()
        self.S = nn.Parameter(static)
        if mode == STATIC:
            self.register_parameter("A", None)
            self.register_parameter("U", None)
        else:
            a = torch.empty(rank, in_features, dtype=torch.float32)
            nn.init.normal_(a, mean=0.0, std=generator_std, generator=generator)
            self.A = nn.Parameter(a)
            self.U = nn.Parameter(torch.zeros(rank, window, channels, dtype=torch.float32))
        self.stats: dict[str, torch.Tensor] | None = None

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, channels={self.channels}, window={self.window}, "
            f"causal={self.causal}, rank={self.rank}, mode={self.mode}"
        )

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, steps = h.shape[0], h.shape[1]
        past = x.shape[1] - steps
        if past < 0:
            raise ValueError("x ngắn hơn h")
        if past and not self.causal:
            raise ValueError("chỉ tích chập nhân quả mới nhận ngữ cảnh từ cache")
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            weight = None if mask is None else mask[:, :, None].to(torch.float32)
            if weight is not None:
                xf = xf * weight if not past else torch.cat([xf[:, :past], xf[:, past:] * weight], 1)
            low = None
            if self.mode != STATIC:
                z = h.float() @ self.A.float().t()
                if weight is not None:
                    z = z * weight
                low = (z @ self.U.float().reshape(self.rank, -1)).view(
                    batch, steps, self.window, self.channels
                )
            static = self.S.float()
            out = None
            for j, offset in enumerate(self.offsets):
                shifted = _shift(xf, offset)[:, past:]
                if self.mode == DYNAMIC:
                    term = (low[:, :, j] + static[j]) * shifted
                else:
                    term = static[j] * shifted
                    if self.mode == MATCHED:
                        if past:
                            raise ValueError("nhánh khớp tham số không hỗ trợ ngữ cảnh từ cache")
                        term = term + _shift(low[:, :, j], offset)
                out = term if out is None else out + term
            if self.stats is not None:
                self._record(xf[:, past:], out, low, weight)
        return out

    @torch.no_grad()
    def _record(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        low: torch.Tensor | None,
        weight: torch.Tensor | None,
    ) -> None:
        if weight is None:
            weight = torch.ones(*x.shape[:2], 1, dtype=torch.float32, device=x.device)
        stats = self.stats
        updates = {
            "positions": weight.sum(),
            "input_sq": (x.square() * weight).sum(),
            "output_sq": (out.square() * weight).sum(),
        }
        if low is not None:
            w4 = weight[..., None]
            updates["low_sq"] = (low.square() * w4).sum()
            updates["low_sum"] = (low * w4).sum((0, 1))
            updates["low_sum_sq"] = (low.square() * w4).sum((0, 1))
        for key, value in updates.items():
            stats[key] = stats[key] + value if key in stats else value.clone()

    def summary(self) -> dict[str, float | None]:
        """Đo tỷ lệ chuẩn đầu ra tích chập, phần động và phương sai bộ lọc trên các lô đã ghi."""
        stats = self.stats or {}
        positions = float(stats.get("positions", 0.0))
        result: dict[str, float | None] = {
            "positions": positions,
            "output_to_input": None,
            "low_rank_to_static": None,
            "filter_variance": None,
        }
        if positions <= 0:
            return result
        input_sq = float(stats["input_sq"])
        if input_sq > 0:
            result["output_to_input"] = math.sqrt(float(stats["output_sq"]) / input_sq)
        if "low_sq" in stats:
            static_norm = float(self.S.detach().float().norm())
            if static_norm > 0:
                result["low_rank_to_static"] = (
                    math.sqrt(float(stats["low_sq"]) / positions) / static_norm
                )
        if "low_sum" in stats and self.mode == DYNAMIC:
            mean = stats["low_sum"] / positions
            variance = (stats["low_sum_sq"] / positions - mean.square()).clamp_min(0.0)
            result["filter_variance"] = float(variance.mean())
        return result


class _MaskSource:
    """Mặt nạ 2D của lần gọi encoder gần nhất, dùng chung cho mọi phép chiếu được bọc."""

    def __init__(self) -> None:
        self.mask: torch.Tensor | None = None


class _MaskCapture:
    def __init__(self, source: _MaskSource) -> None:
        self.source = source

    def __call__(self, module: nn.Module, args: tuple, kwargs: dict) -> None:
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) > 1:
            mask = args[1]
        if mask is not None and mask.dim() != 2:
            raise ValueError("encoder có DSC cần attention_mask 2D để che padding")
        # Giữ lại sau lượt forward vì gradient checkpointing tính lại các block khi backward.
        self.source.mask = mask


class ConvProjection(nn.Module):
    """Bọc phép chiếu Q/K/V: y = L(h); trả về y + conv(y; h)."""

    def __init__(self, linear: nn.Linear, conv: DynamicShortConv, source: _MaskSource) -> None:
        super().__init__()
        self.linear = linear
        self.conv = conv
        self.source = source

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        y = self.linear(hidden_states)
        mask = self.source.mask
        if mask is not None and tuple(mask.shape) != tuple(y.shape[:2]):
            raise ValueError("attention_mask không khớp độ dài chuỗi của encoder")
        return y + self.conv(y, hidden_states, mask).to(y.dtype)


class ExtraFeedForward(nn.Module):
    """Thêm đơn vị vào MLP của T5 (A1-mlp): chiếu vào N(0; 0,02²), chiếu ra khởi tạo 0."""

    def __init__(
        self,
        dense: nn.Module,
        units: int,
        *,
        generator: torch.Generator | None = None,
        std: float = GENERATOR_STD,
    ) -> None:
        super().__init__()
        self.dense = dense
        self.gated = hasattr(dense, "wi_0")
        d_model = dense.wo.out_features
        self.units = units
        wi = torch.empty(units * (2 if self.gated else 1), d_model, dtype=torch.float32)
        nn.init.normal_(wi, mean=0.0, std=std, generator=generator)
        self.wi = nn.Parameter(wi)
        self.wo = nn.Parameter(torch.zeros(d_model, units, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.dense(hidden_states)
        inner = F.linear(hidden_states.to(self.wi.dtype), self.wi)
        if self.gated:
            gate, linear = inner.chunk(2, dim=-1)
            inner = self.dense.act(gate) * linear
        else:
            inner = self.dense.act(inner)
        inner = self.dense.dropout(inner)
        return out + F.linear(inner, self.wo).to(out.dtype)


class GatedDeltaNetConv(nn.Module):
    """Thay conv1d của Gated DeltaNet bằng DSC, giữ kernel tĩnh trong conv.S."""

    def __init__(self, original: nn.Conv1d, conv: DynamicShortConv) -> None:
        super().__init__()
        self.conv = conv
        self.kernel_size = original.kernel_size
        object.__setattr__(self, "_original", original)
        self.generator_input: torch.Tensor | None = None
        self.position_mask: torch.Tensor | None = None

    def original(self) -> nn.Conv1d:
        return self._original.to(device=self.conv.S.device)

    def causal_forward(
        self,
        conv1d: nn.Module,
        hidden_states: torch.Tensor,
        cache: object | None,
        layer_idx: int,
        activation: str | None = None,
        state_idx: int = 0,
        **kwargs: object,
    ) -> torch.Tensor:
        """Cùng chữ ký với causal_conv1d_forward của transformers; hidden_states [B, C, T]."""
        if conv1d is not self:
            raise RuntimeError("causal_conv1d_forward được gọi với conv1d của lớp khác")
        h = self.generator_input
        steps = hidden_states.shape[-1]
        if h is None or h.shape[1] != steps:
            raise RuntimeError("thiếu đầu vào bộ sinh bộ lọc cho lớp Gated DeltaNet")
        full = hidden_states
        if cache is not None:
            # Cache chứa ngữ cảnh và đầu vào mới khi giải mã; prefill đệm trái và lưu W đầu vào cuối.
            full = cache.update_conv_state(
                hidden_states, layer_idx, state_idx=state_idx, conv_kernel_size=self.kernel_size[0]
            )
        mask = self.position_mask
        if mask is not None and (mask.dim() != 2 or mask.shape[1] != steps):
            mask = None
        out = self.conv(full.transpose(1, 2), h, mask)
        if activation is not None:
            from transformers.activations import ACT2FN

            out = ACT2FN[activation](out)
        return out.transpose(1, 2).to(hidden_states.dtype)


def _gdn_forward(self: nn.Module, *args: object, **kwargs: object) -> object:
    shim = self.conv1d
    hidden = args[0] if args else kwargs["hidden_states"]
    mask = kwargs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.dim() == 2 and mask.shape[1] == hidden.shape[1]:
        hidden = hidden * mask[:, :, None].to(hidden.dtype)
    else:
        mask = None
    shim.generator_input = hidden
    shim.position_mask = mask
    namespace = sys.modules[type(self).__module__].__dict__
    previous = namespace["causal_conv1d_forward"]
    # Chỉ thay hàm tích chập toàn cục trong lúc lớp này chạy để giữ nguyên các nhánh cache và giải mã.
    namespace["causal_conv1d_forward"] = shim.causal_forward
    try:
        return type(self).forward(self, *args, **kwargs)
    finally:
        namespace["causal_conv1d_forward"] = previous
        shim.generator_input = None
        shim.position_mask = None


@dataclass(frozen=True)
class Attachment:
    arm: str
    window: int
    rank: int
    layers: int
    modules: int
    added_parameters: int
    seed: int


def attachment(model: nn.Module) -> Attachment | None:
    return getattr(model, _ATTACHMENT_ATTR, None)


def describe(model: nn.Module) -> dict[str, object]:
    """Thông tin nhánh để ghi provenance."""
    info = attachment(model)
    return {"arm": "none"} if info is None else asdict(info)


def _t5_encoder(model: nn.Module) -> nn.Module:
    encoder = getattr(model, "encoder", None)
    if encoder is None and hasattr(model, "block"):
        encoder = model
    if encoder is None or not hasattr(encoder, "block"):
        raise TypeError("cần T5EncoderModel, T5ForConditionalGeneration hoặc T5Stack")
    if getattr(encoder, "is_decoder", False):
        raise TypeError("DSC của nhánh A chỉ gắn vào encoder")
    return encoder


def _t5_config(model: nn.Module) -> object:
    config = getattr(model, "config", None)
    if config is None:
        raise TypeError("mô hình không có config")
    return config


def _qkv_parameters(config: object, arm: str, window: int, rank: int) -> int:
    d_model = config.d_model
    inner = config.num_heads * config.d_kv
    static = window * inner
    per_projection = static if ARM_MODES[arm] == STATIC else rank * d_model + rank * window * inner + static
    return 3 * config.num_layers * per_projection


def mlp_units_per_layer(config: object, window: int = ENCODER_WINDOW, rank: int = DEFAULT_RANK) -> int:
    """Số đơn vị MLP thêm mỗi lớp encoder để A1-mlp gần nhất với số tham số của A2."""
    gap = _qkv_parameters(config, "A2", window, rank) - _qkv_parameters(config, "A1", window, rank)
    per_unit = config.d_model * (3 if config.is_gated_act else 2)
    return max(1, round(gap / (config.num_layers * per_unit)))


def _qwen_text_config(config: object) -> object:
    return getattr(config, "text_config", None) or config


def expected_added_parameters(
    config: object, arm: str, *, window: int | None = None, rank: int = DEFAULT_RANK
) -> int:
    """Số tham số mới tính từ config, không cần dựng mô hình. Với B2, S thay kernel tĩnh có sẵn nên
    không tính (khớp con số 7,37 triệu của Qwen3.5-0.8B trong mục 5.5)."""
    if arm == "A0":
        return 0
    if arm in BYT5_ARMS:
        window = ENCODER_WINDOW if window is None else window
        total = _qkv_parameters(config, arm, window, rank)
        if arm == "A1-mlp":
            per_unit = config.d_model * (3 if config.is_gated_act else 2)
            total += config.num_layers * mlp_units_per_layer(config, window, rank) * per_unit
        return total
    if arm == "B2":
        text = _qwen_text_config(config)
        window = text.linear_conv_kernel_dim if window is None else window
        conv_dim = (
            2 * text.linear_num_key_heads * text.linear_key_head_dim
            + text.linear_num_value_heads * text.linear_value_head_dim
        )
        layers = list(text.layer_types).count("linear_attention")
        return layers * (text.hidden_size * rank + rank * window * conv_dim)
    raise ValueError(f"nhánh không hợp lệ: {arm}")


def attach_byt5(
    model: nn.Module,
    arm: str,
    *,
    window: int = ENCODER_WINDOW,
    rank: int = DEFAULT_RANK,
    seed: int = 0,
) -> Attachment:
    """Gắn DSC vào Q/K/V của mọi lớp encoder sau khi mô hình đã ở đúng thiết bị và dtype."""
    if arm not in BYT5_ARMS:
        raise ValueError(f"nhánh ByT5 phải thuộc {BYT5_ARMS}")
    if attachment(model) is not None:
        raise RuntimeError("mô hình đã được gắn DSC; gọi detach() trước")
    encoder = _t5_encoder(model)
    config = _t5_config(model)
    blocks = list(encoder.block)
    modules = 0
    if arm != "A0":
        generator = torch.Generator().manual_seed(seed)
        source = _MaskSource()
        encoder.register_forward_pre_hook(_MaskCapture(source), with_kwargs=True)
        units = mlp_units_per_layer(config, window, rank) if arm == "A1-mlp" else 0
        for block in blocks:
            attention = block.layer[0].SelfAttention
            for name in ("q", "k", "v"):
                linear = getattr(attention, name)
                conv = DynamicShortConv(
                    linear.in_features,
                    linear.out_features,
                    window,
                    causal=False,
                    rank=rank,
                    mode=ARM_MODES[arm],
                    generator=generator,
                ).to(device=linear.weight.device)
                setattr(attention, name, ConvProjection(linear, conv, source))
                modules += 1
            if units:
                feed_forward = block.layer[-1]
                extra = ExtraFeedForward(feed_forward.DenseReluDense, units, generator=generator)
                feed_forward.DenseReluDense = extra.to(device=extra.dense.wo.weight.device)
                modules += 1
    info = Attachment(
        arm=arm,
        window=window,
        rank=rank,
        layers=len(blocks) if arm != "A0" else 0,
        modules=modules,
        added_parameters=added_parameters(model),
        seed=seed,
    )
    object.__setattr__(model, _ATTACHMENT_ATTR, info)
    return info


def _is_gated_deltanet(module: nn.Module) -> bool:
    return type(module).__name__.endswith("GatedDeltaNet") and hasattr(module, "in_proj_qkv")


def attach_qwen_gdn(model: nn.Module, *, rank: int = DEFAULT_RANK, seed: int = 0) -> Attachment:
    """Thay tích chập tĩnh của Gated DeltaNet bằng DSC nhân quả với tham số fp32."""
    if attachment(model) is not None:
        raise RuntimeError("mô hình đã được gắn DSC; gọi detach() trước")
    layers = [m for m in model.modules() if _is_gated_deltanet(m)]
    if not layers:
        raise TypeError("không tìm thấy lớp Gated DeltaNet")
    # Kiểm tra mọi lớp trước khi sửa lớp nào để lỗi không để lại mô hình gắn dở.
    for layer in layers:
        conv1d = layer.conv1d
        if not isinstance(conv1d, nn.Conv1d):
            raise TypeError("conv1d của lớp Gated DeltaNet không phải nn.Conv1d")
        if conv1d.bias is not None:
            raise ValueError("chưa hỗ trợ tích chập có bias")
        if "causal_conv1d_forward" not in sys.modules[type(layer).__module__].__dict__:
            raise RuntimeError("phiên bản transformers không gọi causal_conv1d_forward")
        if "forward" in layer.__dict__:
            # Thường là hook của accelerate (device_map nhiều thiết bị hoặc offload); ghi đè sẽ mất hook.
            raise RuntimeError("forward của lớp Gated DeltaNet đã bị thay; nạp mô hình không dùng hook")
    generator = torch.Generator().manual_seed(seed)
    window = None
    for layer in layers:
        conv1d = layer.conv1d
        window = conv1d.kernel_size[0]
        # conv1d.weight[c, 0, W−1] nhân với x_t; nhánh j của DSC nhân với x_{t−j}.
        static = conv1d.weight.detach().squeeze(1).flip(-1).t()
        conv = DynamicShortConv(
            layer.in_proj_qkv.in_features,
            conv1d.out_channels,
            window,
            causal=True,
            rank=rank,
            mode=DYNAMIC,
            static_init=static,
            generator=generator,
        )
        layer.conv1d = GatedDeltaNetConv(conv1d, conv).to(device=conv1d.weight.device)
        layer.forward = types.MethodType(_gdn_forward, layer)
    info = Attachment(
        arm="B2",
        window=window,
        rank=rank,
        layers=len(layers),
        modules=len(layers),
        added_parameters=added_parameters(model),
        seed=seed,
    )
    object.__setattr__(model, _ATTACHMENT_ATTR, info)
    return info


def attach(model: nn.Module, arm: str, **options: int) -> Attachment:
    if arm in BYT5_ARMS:
        return attach_byt5(model, arm, **options)
    if arm in QWEN_ARMS:
        return attach_qwen_gdn(model, **options)
    raise ValueError(f"nhánh không hợp lệ: {arm}")


def detach(model: nn.Module) -> None:
    """Gỡ mọi module đã gắn, trả lại đúng module gốc (với B2 là kernel tĩnh ban đầu, không phải S đã
    huấn luyện)."""
    for module in list(model.modules()):
        hooks = module._forward_pre_hooks
        stale = [key for key, hook in hooks.items() if isinstance(hook, _MaskCapture)]
        for key in stale:
            del hooks[key]
            module._forward_pre_hooks_with_kwargs.pop(key, None)
        for name, child in list(module.named_children()):
            if isinstance(child, ConvProjection):
                setattr(module, name, child.linear)
            elif isinstance(child, ExtraFeedForward):
                setattr(module, name, child.dense)
            elif isinstance(child, GatedDeltaNetConv):
                setattr(module, name, child.original())
                module.__dict__.pop("forward", None)
    if _ATTACHMENT_ATTR in model.__dict__:
        object.__delattr__(model, _ATTACHMENT_ATTR)


def _own_parameters(model: nn.Module) -> Iterator[tuple[str, nn.Module, nn.Parameter]]:
    for name, module in model.named_modules():
        if isinstance(module, (DynamicShortConv, ExtraFeedForward)):
            for param_name, param in module.named_parameters(recurse=False):
                yield f"{name}.{param_name}" if name else param_name, module, param


def dsc_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Tham số của các module đã gắn (A, U, S và đơn vị MLP thêm)."""
    return [param for _, _, param in _own_parameters(model)]


def added_parameters(model: nn.Module) -> int:
    """Số tham số mới so với mô hình gốc; S thay kernel tĩnh của Gated DeltaNet không được tính."""
    total = sum(param.numel() for param in dsc_parameters(model))
    for module in model.modules():
        if isinstance(module, GatedDeltaNetConv):
            total -= module.conv.S.numel()
    return total


def dsc_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Chỉ trọng số của các module đã gắn, để lưu cùng adapter LoRA."""
    return {name: param.detach().clone() for name, _, param in _own_parameters(model)}


def load_dsc_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Nạp lại trọng số từ dsc_state_dict vào mô hình đã gắn cùng nhánh."""
    own = {name: param for name, _, param in _own_parameters(model)}
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    if missing or unexpected:
        raise KeyError(f"khoá không khớp: thiếu {missing[:3]}, thừa {unexpected[:3]}")
    with torch.no_grad():
        for name, param in own.items():
            param.copy_(state[name])


def gdn_conv_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Kernel tích chập của các lớp Gated DeltaNet (conv1d.weight, hoặc S khi đã gắn B2), dùng để
    đóng băng (B0) hoặc huấn luyện (B1) tích chập và để đặt weight decay 0 cho S."""
    params = []
    for module in model.modules():
        if _is_gated_deltanet(module):
            conv = module.conv1d
            params.append(conv.conv.S if isinstance(conv, GatedDeltaNetConv) else conv.weight)
    return params


def weight_growth(model: nn.Module) -> dict[str, dict[str, float | None]]:
    """‖U‖/‖W_q‖ và ‖S‖/‖W_q‖ cho từng phép chiếu Q/K/V có DSC (kiểm thử 200 bước ở mục 5.5)."""
    rows: dict[str, dict[str, float | None]] = {}
    for name, module in model.named_modules():
        query = getattr(module, "q", None)
        if not isinstance(query, ConvProjection):
            continue
        reference = float(query.linear.weight.detach().float().norm())
        for proj_name in ("q", "k", "v"):
            proj = getattr(module, proj_name)
            conv = proj.conv
            u = None if conv.U is None else float(conv.U.detach().float().norm()) / reference
            s = float(conv.S.detach().float().norm()) / reference
            rows[f"{name}.{proj_name}"] = {"U": u, "S": s}
    return rows


@contextmanager
def recording_statistics(model: nn.Module) -> Iterator[dict[str, dict[str, float | None]]]:
    """Ghi chẩn đoán trong khối with; dict trả về được điền khi ra khỏi khối, khoá là tên module."""
    convs = {name: m for name, m in model.named_modules() if isinstance(m, DynamicShortConv)}
    for conv in convs.values():
        conv.stats = {}
    result: dict[str, dict[str, float | None]] = {}
    try:
        yield result
    finally:
        for name, conv in convs.items():
            result[name] = conv.summary()
            conv.stats = None
