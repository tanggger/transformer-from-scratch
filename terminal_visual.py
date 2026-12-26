"""与模型解耦的纯终端观测与可视化工具。

设计借鉴公开项目的成熟边界：Harvard Annotated Transformer 将训练、greedy
decoding 与 attention 展示拆开；minGPT 通过训练事件/callback 暴露状态。这里使用
PyTorch forward hooks 实现同样的旁路观测，不要求 Transformer 核心代码配合。
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm


def _first_tensor(value: Any) -> Tensor | None:
    """从 Tensor、tuple/list 或 dict 中找到第一个张量。"""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, dict):
        for item in value.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def _tensor_shapes(value: Any) -> list[tuple[int, ...]]:
    """提取嵌套输入中的张量 shape，不执行任何设备计算。"""
    if isinstance(value, Tensor):
        return [tuple(value.shape)]
    if isinstance(value, (tuple, list)):
        return [shape for item in value for shape in _tensor_shapes(item)]
    if isinstance(value, dict):
        return [shape for item in value.values() for shape in _tensor_shapes(item)]
    return []


def _sample_stats(tensor: Tensor, sample_size: int = 2048) -> str:
    """只搬运少量样本到 CPU 后统计，避免在 MPS 上引入额外统计算子。"""
    if tensor.numel() == 0:
        return "empty"
    sample = tensor.detach().reshape(-1)[:sample_size].float().cpu()
    finite = torch.isfinite(sample)
    finite_count = int(finite.sum().item())
    if finite_count == 0:
        return "finite=0%"
    values = sample[finite]
    finite_ratio = finite_count / sample.numel()
    return (
        f"mean={values.mean().item():+.3f} std={values.std(unbiased=False).item():.3f} "
        f"range=[{values.min().item():+.3f},{values.max().item():+.3f}] "
        f"finite={finite_ratio:.0%}"
    )


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _sparkline(values: Sequence[float], width: int = 24) -> str:
    """将指标历史压缩为一个终端 sparkline。"""
    if not values:
        return ""
    sampled = list(values[-width:])
    low, high = min(sampled), max(sampled)
    levels = "▁▂▃▄▅▆▇█"
    if math.isclose(low, high):
        return levels[len(levels) // 2] * len(sampled)
    return "".join(
        levels[round((value - low) / (high - low) * (len(levels) - 1))]
        for value in sampled
    )


def _bar(value: float, maximum: float = 1.0, width: int = 12) -> str:
    ratio = 0.0 if maximum <= 0 else min(max(value / maximum, 0.0), 1.0)
    filled = round(ratio * width)
    return "█" * filled + "░" * (width - filled)


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """无第三方依赖的等宽文本表格，自动根据内容计算列宽。"""
    string_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max(len(str(header)), *(len(row[index]) for row in string_rows))
        for index, header in enumerate(headers)
    ]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    print(border)
    print("| " + " | ".join(str(header).ljust(widths[index]) for index, header in enumerate(headers)) + " |")
    print(border)
    for row in string_rows:
        print("| " + " | ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)) + " |")
    print(border)


@dataclass
class _TraceEvent:
    path: str
    input_shapes: list[tuple[int, ...]]
    output_shape: tuple[int, ...] | None
    dtype: str
    device: str
    stats: str


class TerminalObserver:
    """通过 forward hooks 旁路观察模型，不修改模型 forward 或返回值。

    只有处于 ``trace(...)`` 上下文时 hook 才采样；关闭开关时不注册任何 hook。
    """

    def __init__(self, model: nn.Module, enabled: bool = True) -> None:
        self.enabled = enabled
        self._events: list[_TraceEvent] = []
        self._trace_active = False
        self._handles: list[Any] = []
        if enabled:
            self._attach(model)

    def _attach(self, model: nn.Module) -> None:
        modules: list[tuple[str, nn.Module]] = [
            ("encoder.position", model.encoder.position_encoding),
            *[(f"encoder.layer[{index}]", layer) for index, layer in enumerate(model.encoder.layers)],
            ("decoder.position", model.decoder.position_encoding),
            *[(f"decoder.layer[{index}]", layer) for index, layer in enumerate(model.decoder.layers)],
            ("output.projection", model.output_projection),
        ]
        for path, module in modules:
            self._handles.append(module.register_forward_hook(self._make_hook(path)))

    def _make_hook(self, path: str):
        def hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if not self._trace_active:
                return
            tensor = _first_tensor(output)
            if tensor is None:
                return
            self._events.append(
                _TraceEvent(
                    path=path,
                    input_shapes=_tensor_shapes(inputs),
                    output_shape=tuple(tensor.shape),
                    dtype=str(tensor.dtype).removeprefix("torch."),
                    device=str(tensor.device),
                    stats=_sample_stats(tensor),
                )
            )

        return hook

    @contextmanager
    def trace(self, title: str, active: bool = True, metadata: str = "") -> Iterator[None]:
        """采样一次完整调用链，并在结束时按 Encoder/Decoder 层级打印。"""
        should_trace = self.enabled and active
        if not should_trace:
            yield
            return
        self._events = []
        self._trace_active = True
        started = time.perf_counter()
        try:
            yield
        finally:
            self._trace_active = False
            self._print_trace(title, time.perf_counter() - started, metadata)

    def _print_trace(self, title: str, elapsed: float, metadata: str) -> None:
        print(f"\n[执行链] {title}")
        if metadata:
            print(f"  context: {metadata}")
        print(f"  host elapsed: {elapsed * 1000:.2f} ms（MPS 异步，仅作流程参考）")
        groups = (("encoder.", "Encoder"), ("decoder.", "Decoder"), ("output.", "Output"))
        for prefix, group_name in groups:
            events = [event for event in self._events if event.path.startswith(prefix)]
            if not events:
                continue
            print(f"  +-- {group_name}")
            for event in events:
                name = event.path.removeprefix(prefix)
                inputs = ", ".join(map(str, event.input_shapes)) or "-"
                print(
                    f"  |   +-- {name:<14} in={inputs:<28} out={event.output_shape} "
                    f"{event.dtype}@{event.device}"
                )
                print(f"  |       {event.stats}")

    def print_inputs(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        source_pad_mask: Tensor,
        target_pad_mask: Tensor,
        target_mask: Tensor,
    ) -> None:
        """打印一次前向入口和 mask 覆盖率。"""
        if not self.enabled:
            return
        source_pad = int(source_pad_mask.sum().item())
        target_pad = int(target_pad_mask.sum().item())
        causal_blocked = int(target_mask.sum().item())
        print("\n[前向入口]")
        _print_table(
            ("张量", "shape", "dtype/device", "观测"),
            (
                ("source", str(tuple(source_tokens.shape)), f"{source_tokens.dtype}/{source_tokens.device}", f"pad={source_pad}"),
                ("target", str(tuple(target_tokens.shape)), f"{target_tokens.dtype}/{target_tokens.device}", f"pad={target_pad}"),
                ("src_pad_mask", str(tuple(source_pad_mask.shape)), "bool", f"blocked={source_pad}"),
                ("tgt_pad_mask", str(tuple(target_pad_mask.shape)), "bool", f"blocked={target_pad}"),
                ("causal_mask", str(tuple(target_mask.shape)), "bool", f"blocked={causal_blocked}"),
            ),
        )

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class TrainingDashboard:
    """tqdm 动态 step 指标 + 每 epoch 历史面板，避免逐行刷屏。"""

    def __init__(self, enabled: bool, epochs: int, steps_per_epoch: int) -> None:
        self.enabled = enabled
        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.loss_history: list[float] = []
        self.epoch_losses: list[float] = []
        self.started = time.perf_counter()
        self.progress = tqdm(
            total=epochs * steps_per_epoch,
            desc="train",
            unit="step",
            dynamic_ncols=True,
            disable=not enabled,
        )

    def update_step(
        self,
        epoch: int,
        step: int,
        loss: float,
        learning_rate: float,
        grad_norm: float,
        valid_tokens: int,
        step_seconds: float,
    ) -> None:
        if not self.enabled:
            return
        self.loss_history.append(loss)
        tokens_per_second = valid_tokens / max(step_seconds, 1e-9)
        self.progress.set_postfix(
            epoch=f"{epoch}/{self.epochs}",
            loss=f"{loss:.4f}",
            lr=f"{learning_rate:.2e}",
            grad=f"{grad_norm:.3f}",
            tok_s=f"{tokens_per_second:.0f}",
        )
        self.progress.update(1)
        if epoch == 1 and step == 1:
            tqdm.write(
                "[训练 step 链] batch -> zero_grad -> forward -> "
                f"cross_entropy(valid_tokens={valid_tokens}) -> backward -> "
                f"clip_grad_norm({grad_norm:.3f}) -> optimizer.step"
            )

    def end_epoch(self, epoch: int, average_loss: float, learning_rate: float) -> None:
        if not self.enabled:
            return
        self.epoch_losses.append(average_loss)
        elapsed = time.perf_counter() - self.started
        remaining = elapsed / epoch * (self.epochs - epoch)
        tqdm.write(f"\n[Epoch {epoch}/{self.epochs} 指标]")
        _print_table(
            ("train_loss", "learning_rate", "elapsed", "ETA", "step loss trend"),
            ((
                f"{average_loss:.4f}",
                f"{learning_rate:.2e}",
                _format_seconds(elapsed),
                _format_seconds(remaining),
                _sparkline(self.loss_history),
            ),),
        )
        tqdm.write(
            f"epoch loss trend: {_sparkline(self.epoch_losses)} "
            f"[{min(self.epoch_losses):.4f}, {max(self.epoch_losses):.4f}]"
        )

    def close(self) -> None:
        self.progress.close()


@dataclass(frozen=True)
class PredictionStep:
    step: int
    prefix_length: int
    selected_token: int
    candidates: list[tuple[int, float]]


def print_inference_report(
    source_tokens: Sequence[int],
    generated_tokens: Sequence[int],
    steps: Sequence[PredictionStep],
    eos_idx: int,
) -> None:
    """打印生成摘要、置信度条和逐步 top-3 候选。"""
    stop_reason = "EOS" if generated_tokens and generated_tokens[-1] == eos_idx else "MAX_LENGTH"
    print("\n[自回归推理]")
    print(f"  source    : {' '.join(map(str, source_tokens))}")
    print(f"  generated : {' '.join(map(str, generated_tokens))}")
    print(f"  stop      : {stop_reason} | new_tokens={max(0, len(generated_tokens) - 1)}")
    rows = []
    for item in steps:
        top_probability = item.candidates[0][1]
        candidates = " | ".join(
            f"#{rank} id={token_id} {probability:.2%}"
            for rank, (token_id, probability) in enumerate(item.candidates, 1)
        )
        rows.append(
            (
                str(item.step),
                str(item.prefix_length),
                str(item.selected_token),
                f"{_bar(top_probability)} {top_probability:.2%}",
                candidates,
            )
        )
    _print_table(("step", "prefix", "pick", "confidence", "top-3 candidates"), rows)


def extract_attention_head(
    attention_maps: dict[str, list[Tensor]],
    attention_kind: str,
    layer_index: int,
    head_index: int,
    batch_index: int = 0,
) -> Tensor:
    """从指定类型、层、头和 batch 样本抽取二维注意力矩阵。"""
    if attention_kind not in attention_maps:
        raise ValueError(f"未知 attention_kind: {attention_kind}")
    layers = attention_maps[attention_kind]
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"layer_index={layer_index} 越界，可选范围 0..{len(layers) - 1}")
    attention = layers[layer_index]
    if not 0 <= head_index < attention.size(1):
        raise IndexError(f"head_index={head_index} 越界，可选范围 0..{attention.size(1) - 1}")
    if not 0 <= batch_index < attention.size(0):
        raise IndexError("batch_index 越界")
    return attention[batch_index, head_index]


def print_attention_heatmap(
    attention: Tensor,
    query_labels: Sequence[str] | None = None,
    key_labels: Sequence[str] | None = None,
    title: str = "Attention",
    max_tokens: int = 32,
) -> None:
    """高信息密度字符热力图：全局概率刻度、token 索引和每行峰值摘要。"""
    if attention.dim() != 2:
        raise ValueError("attention 必须是 (query_len, key_len) 二维矩阵")
    matrix = attention.detach().float().cpu()
    query_count = min(matrix.size(0), max_tokens)
    key_count = min(matrix.size(1), max_tokens)
    matrix = matrix[:query_count, :key_count]
    query_labels = list(query_labels or map(str, range(query_count)))[:query_count]
    key_labels = list(key_labels or map(str, range(key_count)))[:key_count]

    levels = " ·░▒▓█"
    maximum = max(matrix.max().item(), 1e-12)
    indices = (matrix / maximum * (len(levels) - 1)).round().long()
    label_width = max(7, *(len(label) for label in query_labels))

    print(f"\n[注意力] {title}")
    print(
        f"  shape={tuple(attention.shape)} displayed={query_count}x{key_count} "
        f"min={matrix.min().item():.4f} max={maximum:.4f} "
        "scale=global"
    )
    print("  legend: ' '=0  ·=very-low  ░=low  ▒=mid  ▓=high  █=max")
    print(" " * (label_width + 6) + "".join(f"{index:>3}" for index in range(key_count)))
    print(" " * (label_width + 6) + "".join(f"{label[-2:]:>3}" for label in key_labels))
    for row, label in enumerate(query_labels):
        cells = "".join(f"{levels[index.item()]:>3}" for index in indices[row])
        peak_index = int(matrix[row].argmax().item())
        peak_value = matrix[row, peak_index].item()
        print(
            f"q{row:02d} {label:>{label_width}} |{cells} | "
            f"peak=k{peak_index:02d}({key_labels[peak_index]}) {peak_value:.3f}"
        )
    if attention.size(0) > max_tokens or attention.size(1) > max_tokens:
        print(f"  ... 已裁剪到前 {max_tokens} 个 query/key，避免终端换行刷屏")
