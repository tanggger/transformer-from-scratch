"""从零实现《Attention Is All You Need》标准 Encoder-Decoder Transformer。

仅依赖 PyTorch 与 tqdm；不调用 ``torch.nn.Transformer`` 或其子模块。
直接运行本文件会依次执行前向传播校验、短训练和贪心解码演示。
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm


def select_device() -> torch.device:
    """优先选择 Apple Silicon 的 MPS，其他环境自动回退到 CPU。"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_causal_mask(seq_len: int, device: torch.device | None = None) -> Tensor:
    """创建因果掩码 ``(seq_len, seq_len)``；True 表示该位置不可见。"""
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    dropout: nn.Dropout | None = None,
) -> tuple[Tensor, Tensor]:
    """严格按论文公式计算缩放点积注意力。

    参数维度：
        query: ``(batch, heads, query_len, d_k)``
        key/value: ``(batch, heads, key_len, d_k)``
        mask: 可广播到 ``(batch, heads, query_len, key_len)``，True 表示屏蔽

    返回：注意力输出和 dropout 前的注意力概率。全被屏蔽的行安全地返回全零。
    """
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))

    if mask is not None:
        mask = mask.to(device=scores.device, dtype=torch.bool)
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

    attention_weights = torch.softmax(scores, dim=-1)
    if mask is not None:
        # softmax 对“整行均为最小值”会给出均匀分布；再次清零并归一化可正确
        # 处理整条序列都是 padding 的边界情况。
        attention_weights = attention_weights.masked_fill(mask, 0.0)
        denominator = attention_weights.sum(dim=-1, keepdim=True)
        attention_weights = torch.where(
            denominator > 0,
            attention_weights / denominator.clamp_min(torch.finfo(scores.dtype).tiny),
            torch.zeros_like(attention_weights),
        )

    dropped_weights = dropout(attention_weights) if dropout is not None else attention_weights
    output = torch.matmul(dropped_weights, value)
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """论文中的多头注意力，可用于自注意力和 Encoder-Decoder 交叉注意力。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        self.attention_dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor: Tensor) -> Tensor:
        """``(batch, seq, d_model) -> (batch, heads, seq, d_k)``。"""
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # 四个线性映射对应论文中的 W_Q、W_K、W_V 与 W_O。
        projected_query = self._split_heads(self.query_projection(query))
        projected_key = self._split_heads(self.key_projection(key))
        projected_value = self._split_heads(self.value_projection(value))

        attended, attention_weights = scaled_dot_product_attention(
            projected_query,
            projected_key,
            projected_value,
            mask=mask,
            dropout=self.attention_dropout,
        )

        # 拼接所有头：(batch, heads, seq, d_k) -> (batch, seq, d_model)。
        batch_size, _, query_len, _ = attended.shape
        attended = (
            attended.transpose(1, 2).contiguous().view(batch_size, query_len, self.d_model)
        )
        return self.output_projection(attended), attention_weights


class PositionalEncoding(nn.Module):
    """正弦余弦位置编码，并通过 ``learnable=True`` 切换为可学习位置编码。"""

    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        dropout: float,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.learnable = learnable
        self.dropout = nn.Dropout(dropout)

        if learnable:
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
        else:
            positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
            frequencies = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32)
                * (-math.log(10000.0) / d_model)
            )
            encoding = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
            encoding[:, 0::2] = torch.sin(positions * frequencies)
            # d_model 为奇数时，cos 通道比 sin 通道少一个。
            encoding[:, 1::2] = torch.cos(positions * frequencies[: encoding[:, 1::2].shape[1]])
            self.register_buffer("encoding", encoding.unsqueeze(0), persistent=True)

    def forward(self, token_embeddings: Tensor) -> Tensor:
        # token_embeddings: (batch, seq_len, d_model)
        seq_len = token_embeddings.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"序列长度 {seq_len} 超过 max_seq_len={self.max_seq_len}"
            )

        if self.learnable:
            positions = torch.arange(seq_len, device=token_embeddings.device)
            positional = self.position_embedding(positions).unsqueeze(0)
        else:
            positional = self.encoding[:, :seq_len].to(dtype=token_embeddings.dtype)
        return self.dropout(token_embeddings + positional)


class PositionwiseFeedForward(nn.Module):
    """逐位置前馈网络：Linear(d_model,d_ff) -> ReLU -> Dropout -> Linear。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)


class EncoderLayer(nn.Module):
    """标准 Encoder 层：自注意力 + FFN，均使用残差、dropout、Post-LN。"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, inputs: Tensor, self_attention_mask: Tensor | None) -> tuple[Tensor, Tensor]:
        attention_output, attention_weights = self.self_attention(
            inputs, inputs, inputs, self_attention_mask
        )
        hidden = self.attention_norm(inputs + self.attention_dropout(attention_output))
        ffn_output = self.feed_forward(hidden)
        output = self.ffn_norm(hidden + self.ffn_dropout(ffn_output))
        return output, attention_weights


class DecoderLayer(nn.Module):
    """标准 Decoder 层：掩码自注意力 + 交叉注意力 + FFN。"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.self_attention_dropout = nn.Dropout(dropout)
        self.cross_attention_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)
        self.self_attention_norm = nn.LayerNorm(d_model)
        self.cross_attention_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        inputs: Tensor,
        encoder_output: Tensor,
        self_attention_mask: Tensor | None,
        cross_attention_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self_output, self_weights = self.self_attention(
            inputs, inputs, inputs, self_attention_mask
        )
        hidden = self.self_attention_norm(
            inputs + self.self_attention_dropout(self_output)
        )

        cross_output, cross_weights = self.cross_attention(
            hidden, encoder_output, encoder_output, cross_attention_mask
        )
        hidden = self.cross_attention_norm(
            hidden + self.cross_attention_dropout(cross_output)
        )

        ffn_output = self.feed_forward(hidden)
        output = self.ffn_norm(hidden + self.ffn_dropout(ffn_output))
        return output, self_weights, cross_weights


class Encoder(nn.Module):
    """输入嵌入、位置编码和 N 个 EncoderLayer 的完整 Encoder。"""

    def __init__(
        self,
        token_embedding: nn.Embedding,
        d_model: int,
        n_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float,
        max_seq_len: int,
        learnable_positional_encoding: bool,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.embedding_scale = math.sqrt(d_model)
        self.position_encoding = PositionalEncoding(
            d_model, max_seq_len, dropout, learnable_positional_encoding
        )
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        source_tokens: Tensor,
        self_attention_mask: Tensor | None,
        return_attention: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        hidden = self.token_embedding(source_tokens) * self.embedding_scale
        hidden = self.position_encoding(hidden)
        collected_weights: list[Tensor] = []
        for layer in self.layers:
            hidden, weights = layer(hidden, self_attention_mask)
            if return_attention:
                collected_weights.append(weights)
        return hidden, collected_weights


class Decoder(nn.Module):
    """输入嵌入、位置编码和 N 个 DecoderLayer 的完整 Decoder。"""

    def __init__(
        self,
        token_embedding: nn.Embedding,
        d_model: int,
        n_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float,
        max_seq_len: int,
        learnable_positional_encoding: bool,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.embedding_scale = math.sqrt(d_model)
        self.position_encoding = PositionalEncoding(
            d_model, max_seq_len, dropout, learnable_positional_encoding
        )
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        target_tokens: Tensor,
        encoder_output: Tensor,
        self_attention_mask: Tensor | None,
        cross_attention_mask: Tensor | None,
        return_attention: bool = False,
    ) -> tuple[Tensor, dict[str, list[Tensor]]]:
        hidden = self.token_embedding(target_tokens) * self.embedding_scale
        hidden = self.position_encoding(hidden)
        self_weights: list[Tensor] = []
        cross_weights: list[Tensor] = []
        for layer in self.layers:
            hidden, layer_self_weights, layer_cross_weights = layer(
                hidden,
                encoder_output,
                self_attention_mask,
                cross_attention_mask,
            )
            if return_attention:
                self_weights.append(layer_self_weights)
                cross_weights.append(layer_cross_weights)
        return hidden, {"self": self_weights, "cross": cross_weights}


class Transformer(nn.Module):
    """原始论文风格、完整 Encoder-Decoder Transformer。

    源端、目标端 token embedding 与输出 projection 共享同一个权重矩阵，
    因而要求源端和目标端使用同一词表。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        pad_idx: int = 0,
        learnable_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout 必须位于 [0, 1) 范围内")
        if num_layers < 1:
            raise ValueError("num_layers 必须至少为 1")
        if not 0 <= pad_idx < vocab_size:
            raise ValueError("pad_idx 必须位于词表范围内")

        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.encoder = Encoder(
            self.token_embedding,
            d_model,
            n_heads,
            num_layers,
            d_ff,
            dropout,
            max_seq_len,
            learnable_positional_encoding,
        )
        self.decoder = Decoder(
            self.token_embedding,
            d_model,
            n_heads,
            num_layers,
            d_ff,
            dropout,
            max_seq_len,
            learnable_positional_encoding,
        )
        self.output_projection = nn.Linear(d_model, vocab_size, bias=False)
        # 三方权重共享：src embedding = tgt embedding = pre-softmax projection。
        self.output_projection.weight = self.token_embedding.weight
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """使用 Xavier Uniform 初始化所有矩阵参数，LayerNorm 保持 PyTorch 默认值。"""
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.token_embedding.weight[self.pad_idx].zero_()

    @staticmethod
    def _padding_attention_mask(pad_mask: Tensor | None) -> Tensor | None:
        """``(batch, key_len) -> (batch, 1, 1, key_len)``，以便多头广播。"""
        if pad_mask is None:
            return None
        if pad_mask.dim() != 2:
            raise ValueError("padding mask 必须是 (batch, seq_len) 二维张量")
        return pad_mask.to(dtype=torch.bool).unsqueeze(1).unsqueeze(2)

    def encode(
        self,
        source_tokens: Tensor,
        source_pad_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        source_mask = self._padding_attention_mask(source_pad_mask)
        return self.encoder(source_tokens, source_mask, return_attention)

    def decode(
        self,
        target_tokens: Tensor,
        encoder_output: Tensor,
        source_pad_mask: Tensor | None = None,
        target_pad_mask: Tensor | None = None,
        target_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[Tensor, dict[str, list[Tensor]]]:
        target_len = target_tokens.size(1)
        causal_mask = (
            create_causal_mask(target_len, target_tokens.device)
            if target_mask is None
            else target_mask.to(device=target_tokens.device, dtype=torch.bool)
        )
        if causal_mask.shape != (target_len, target_len):
            raise ValueError("target_mask 必须是 (target_len, target_len)")

        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        target_padding = self._padding_attention_mask(target_pad_mask)
        self_attention_mask = (
            causal_mask if target_padding is None else causal_mask | target_padding
        )
        cross_attention_mask = self._padding_attention_mask(source_pad_mask)
        return self.decoder(
            target_tokens,
            encoder_output,
            self_attention_mask,
            cross_attention_mask,
            return_attention,
        )

    def forward(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        source_pad_mask: Tensor | None = None,
        target_pad_mask: Tensor | None = None,
        target_mask: Tensor | None = None,
        return_details: bool = False,
        return_attention: bool = False,
    ) -> Tensor | dict[str, Any]:
        """执行完整前向传播，默认只返回 ``(batch,target_len,vocab)`` logits。"""
        encoder_output, encoder_attention = self.encode(
            source_tokens, source_pad_mask, return_attention
        )
        decoder_output, decoder_attention = self.decode(
            target_tokens,
            encoder_output,
            source_pad_mask,
            target_pad_mask,
            target_mask,
            return_attention,
        )
        logits = self.output_projection(decoder_output)

        if not return_details and not return_attention:
            return logits
        result: dict[str, Any] = {"logits": logits}
        if return_details:
            result.update(
                encoder_output=encoder_output,
                decoder_output=decoder_output,
            )
        if return_attention:
            result["attention"] = {
                "encoder_self": encoder_attention,
                "decoder_self": decoder_attention["self"],
                "decoder_cross": decoder_attention["cross"],
            }
        return result


from terminal_visual import (
    PredictionStep,
    TerminalObserver,
    TrainingDashboard,
    extract_attention_head,
    print_attention_heatmap,
    print_inference_report,
)


# ----------------------------- 可运行演示代码 -----------------------------


def make_synthetic_batch(
    batch_size: int,
    source_len: int,
    vocab_size: int,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """构造复制任务数据，包含变长序列和 padding，便于验证完整训练链路。"""
    source = torch.full((batch_size, source_len), pad_idx, dtype=torch.long)
    target_input = torch.full((batch_size, source_len + 1), pad_idx, dtype=torch.long)
    target_labels = torch.full((batch_size, source_len + 1), pad_idx, dtype=torch.long)
    lengths = torch.randint(2, source_len + 1, (batch_size,))

    for batch_index, length_tensor in enumerate(lengths):
        length = int(length_tensor)
        tokens = torch.randint(3, vocab_size, (length,), dtype=torch.long)
        source[batch_index, :length] = tokens
        target_input[batch_index, 0] = bos_idx
        target_input[batch_index, 1 : length + 1] = tokens
        target_labels[batch_index, :length] = tokens
        target_labels[batch_index, length] = eos_idx

    source = source.to(device)
    target_input = target_input.to(device)
    target_labels = target_labels.to(device)
    source_pad_mask = source.eq(pad_idx)
    target_pad_mask = target_input.eq(pad_idx)
    return source, target_input, target_labels, source_pad_mask, target_pad_mask


def run_forward_demo(
    model: Transformer,
    device: torch.device,
    vocab_size: int,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    observer: TerminalObserver,
    enable_terminal_visual: bool = True,
) -> None:
    """显式创建 src/tgt/padding/causal mask，并校验前向输出维度。"""
    model.eval()
    source, target_input, _, source_pad_mask, target_pad_mask = make_synthetic_batch(
        batch_size=2,
        source_len=6,
        vocab_size=vocab_size,
        pad_idx=pad_idx,
        bos_idx=bos_idx,
        eos_idx=eos_idx,
        device=device,
    )
    target_mask = create_causal_mask(target_input.size(1), device)
    observer.print_inputs(
        source, target_input, source_pad_mask, target_pad_mask, target_mask
    )
    with observer.trace(
        "完整前向传播",
        metadata="embedding -> encoder stack -> decoder stack -> projection",
    ):
        with torch.inference_mode():
            details = model(
                source,
                target_input,
                source_pad_mask=source_pad_mask,
                target_pad_mask=target_pad_mask,
                target_mask=target_mask,
                return_details=True,
            )
    assert isinstance(details, dict)
    if enable_terminal_visual:
        print(
            "[前向出口] "
            f"encoder={tuple(details['encoder_output'].shape)} -> "
            f"decoder={tuple(details['decoder_output'].shape)} -> "
            f"logits={tuple(details['logits'].shape)}"
        )
    expected_shape = (source.size(0), target_input.size(1), vocab_size)
    assert tuple(details["logits"].shape) == expected_shape


def train_demo(
    model: Transformer,
    device: torch.device,
    vocab_size: int,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    epochs: int = 2,
    batches_per_epoch: int = 4,
    batch_size: int = 8,
    source_len: int = 8,
    learning_rate: float = 3e-4,
    observer: TerminalObserver | None = None,
    enable_terminal_visual: bool = True,
) -> None:
    """短训练演示：交叉熵忽略 padding，并展示 tqdm、loss、学习率和 ETA。"""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    dashboard = (
        TrainingDashboard(True, epochs, batches_per_epoch)
        if enable_terminal_visual
        else None
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_number in range(batches_per_epoch):
            step_started = time.perf_counter() if enable_terminal_visual else 0.0
            source, target_input, labels, source_pad_mask, target_pad_mask = make_synthetic_batch(
                batch_size,
                source_len,
                vocab_size,
                pad_idx,
                bos_idx,
                eos_idx,
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            trace_context = (
                observer.trace(
                    f"训练 Epoch {epoch} 首批 forward",
                    active=batch_number == 0,
                    metadata=(
                        f"src={tuple(source.shape)} tgt={tuple(target_input.shape)} "
                        f"src_pad={int(source_pad_mask.sum().item())} "
                        f"tgt_pad={int(target_pad_mask.sum().item())}"
                    ),
                )
                if observer is not None and observer.enabled
                else None
            )
            if trace_context is None:
                logits = model(
                    source,
                    target_input,
                    source_pad_mask=source_pad_mask,
                    target_pad_mask=target_pad_mask,
                )
            else:
                with trace_context:
                    logits = model(
                        source,
                        target_input,
                        source_pad_mask=source_pad_mask,
                        target_pad_mask=target_pad_mask,
                    )
            assert isinstance(logits, Tensor)

            loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            if dashboard is not None:
                dashboard.update_step(
                    epoch=epoch,
                    step=batch_number + 1,
                    loss=loss.item(),
                    learning_rate=optimizer.param_groups[0]["lr"],
                    grad_norm=float(grad_norm),
                    valid_tokens=int(labels.ne(pad_idx).sum().item()),
                    step_seconds=time.perf_counter() - step_started,
                )

        average_loss = total_loss / batches_per_epoch
        current_lr = optimizer.param_groups[0]["lr"]
        if dashboard is not None:
            dashboard.end_epoch(epoch, average_loss, current_lr)
    if dashboard is not None:
        dashboard.close()


def greedy_decode(
    model: Transformer,
    source_tokens: Tensor,
    bos_idx: int,
    eos_idx: int,
    pad_idx: int,
    max_new_tokens: int,
    enable_terminal_visual: bool = True,
    attention_layer: int = 0,
    attention_head: int = 0,
    attention_kind: str = "decoder_cross",
    observer: TerminalObserver | None = None,
) -> Tensor:
    """以 greedy 策略自回归解码，并可输出 top-3 表格和指定注意力热力图。"""
    if source_tokens.dim() != 2 or source_tokens.size(0) != 1:
        raise ValueError("演示用 greedy_decode 要求 source_tokens 形状为 (1, source_len)")

    was_training = model.training
    model.eval()
    source_pad_mask = source_tokens.eq(pad_idx)
    generated = torch.tensor([[bos_idx]], dtype=torch.long, device=source_tokens.device)
    prediction_steps: list[PredictionStep] = []

    with torch.inference_mode():
        if observer is None or not observer.enabled:
            encoder_output, _ = model.encode(source_tokens, source_pad_mask)
        else:
            with observer.trace(
                "推理 Encoder",
                metadata=f"source={source_tokens[0].cpu().tolist()}",
            ):
                encoder_output, _ = model.encode(source_tokens, source_pad_mask)
        for step in range(1, max_new_tokens + 1):
            if observer is None or not observer.enabled:
                decoder_output, _ = model.decode(
                    generated, encoder_output, source_pad_mask=source_pad_mask
                )
            else:
                with observer.trace(
                    "推理 Decoder 首步",
                    active=step == 1,
                    metadata=f"step={step} prefix={generated[0].cpu().tolist()}",
                ):
                    decoder_output, _ = model.decode(
                        generated, encoder_output, source_pad_mask=source_pad_mask
                    )
            next_logits = model.output_projection(decoder_output[:, -1])
            probabilities = torch.softmax(next_logits, dim=-1)
            top_probabilities, top_indices = torch.topk(probabilities, k=3, dim=-1)
            candidates = list(
                zip(
                    top_indices[0].cpu().tolist(),
                    top_probabilities[0].cpu().tolist(),
                )
            )
            next_token = top_indices[:, :1]
            prediction_steps.append(
                PredictionStep(
                    step=step,
                    prefix_length=generated.size(1),
                    selected_token=int(next_token.item()),
                    candidates=candidates,
                )
            )
            generated = torch.cat((generated, next_token), dim=1)
            if next_token.item() == eos_idx:
                break

        if enable_terminal_visual:
            print_inference_report(
                source_tokens[0].cpu().tolist(),
                generated[0].cpu().tolist(),
                prediction_steps,
                eos_idx,
            )

            # 仅在需要显示时重算一次并收集注意力，关闭可视化时无收集开销。
            visual_output = model(
                source_tokens,
                generated,
                source_pad_mask=source_pad_mask,
                return_attention=True,
            )
            assert isinstance(visual_output, dict)
            attention_maps = visual_output["attention"]
            selected = extract_attention_head(
                attention_maps,
                attention_kind,
                attention_layer,
                attention_head,
            )
            if attention_kind == "encoder_self":
                labels = [str(token) for token in source_tokens[0].cpu().tolist()]
                query_labels, key_labels = labels, labels
            elif attention_kind == "decoder_self":
                labels = [str(token) for token in generated[0].cpu().tolist()]
                query_labels, key_labels = labels, labels
            else:
                query_labels = [str(token) for token in generated[0].cpu().tolist()]
                key_labels = [str(token) for token in source_tokens[0].cpu().tolist()]
            print_attention_heatmap(
                selected,
                query_labels=query_labels,
                key_labels=key_labels,
                title=(
                    f"{attention_kind} | layer={attention_layer} | "
                    f"head={attention_head}"
                ),
            )

    model.train(was_training)
    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="标准 Transformer 的 MPS/CPU 可运行演示")
    parser.add_argument(
        "--no-terminal-visual",
        action="store_true",
        help="关闭张量维度、top-3 表格和注意力字符热力图",
    )
    parser.add_argument("--attention-layer", type=int, default=0, help="热力图层号（从 0 开始）")
    parser.add_argument("--attention-head", type=int, default=0, help="热力图头号（从 0 开始）")
    parser.add_argument(
        "--attention-kind",
        choices=("encoder_self", "decoder_self", "decoder_cross"),
        default="decoder_cross",
        help="热力图注意力类型",
    )
    parser.add_argument("--epochs", type=int, default=2, help="demo 训练 epoch 数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enable_terminal_visual = not args.no_terminal_visual
    torch.manual_seed(42)
    device = select_device()
    if enable_terminal_visual:
        print(f"使用设备: {device}")

    # 小尺寸配置仅用于快速验证；模型类默认值对应论文 base 配置。
    pad_idx, bos_idx, eos_idx = 0, 1, 2
    config = {
        "vocab_size": 64,
        "d_model": 64,
        "n_heads": 4,
        "num_layers": 2,
        "d_ff": 128,
        "dropout": 0.1,
        "max_seq_len": 32,
        "pad_idx": pad_idx,
        "learnable_positional_encoding": False,
    }
    model = Transformer(**config).to(device)
    observer = TerminalObserver(model, enabled=enable_terminal_visual)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if enable_terminal_visual:
        print(f"参数量: {parameter_count:,}")

    run_forward_demo(
        model,
        device,
        config["vocab_size"],
        pad_idx,
        bos_idx,
        eos_idx,
        observer,
        enable_terminal_visual,
    )
    train_demo(
        model,
        device,
        config["vocab_size"],
        pad_idx,
        bos_idx,
        eos_idx,
        epochs=args.epochs,
        observer=observer,
        enable_terminal_visual=enable_terminal_visual,
    )

    source = torch.tensor([[8, 15, 23, 9, eos_idx]], dtype=torch.long, device=device)
    greedy_decode(
        model,
        source,
        bos_idx=bos_idx,
        eos_idx=eos_idx,
        pad_idx=pad_idx,
        max_new_tokens=8,
        enable_terminal_visual=enable_terminal_visual,
        attention_layer=args.attention_layer,
        attention_head=args.attention_head,
        attention_kind=args.attention_kind,
        observer=observer,
    )
    observer.close()


if __name__ == "__main__":
    main()


# 增量改进摘要：终端观测借鉴 Harvard Annotated Transformer 对训练、greedy
# decoding、三类 attention 展示的职责拆分，以及 minGPT 的训练事件/callback 思路；
# 新增 hook 执行链、tqdm step 仪表盘、sparkline、候选置信度表和全局刻度字符热力图。
# Transformer 核心模型、mask、参数、嵌入、FFN 与设备选择逻辑未改动。
