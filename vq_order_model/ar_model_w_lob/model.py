from __future__ import annotations

import typing as tp

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

try:
    from .config import OrderARConfig
except ImportError:  # pragma: no cover - direct script execution
    from config import OrderARConfig  # type: ignore


def build_order_llama_config(config: OrderARConfig) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=int(config.vocab_size),
        hidden_size=int(config.hidden_size),
        intermediate_size=int(config.intermediate_size),
        num_hidden_layers=int(config.num_hidden_layers),
        num_attention_heads=int(config.num_attention_heads),
        num_key_value_heads=int(config.num_key_value_heads or config.num_attention_heads),
        max_position_embeddings=int(config.max_position_embeddings),
        rms_norm_eps=float(config.rms_norm_eps),
        rope_theta=float(config.rope_theta),
        attention_dropout=float(config.attention_dropout),
        initializer_range=float(config.initializer_range),
        use_cache=True,
        tie_word_embeddings=bool(config.tie_word_embeddings),
        pad_token_id=config.pad_token_id,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
    )


def build_order_ar_model(config: OrderARConfig) -> LlamaForCausalLM:
    return LlamaForCausalLM(build_order_llama_config(config))


class LobPrefixEncoder(nn.Module):
    def __init__(self, config: OrderARConfig) -> None:
        super().__init__()
        hidden = int(config.hidden_size)
        self.config = config
        self.level_input = nn.Linear(3, hidden)
        self.side_embedding = nn.Embedding(2, hidden)
        self.level_embedding = nn.Embedding(10, hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=int(config.lob_encoder_heads),
            dim_feedforward=hidden * int(config.lob_encoder_ff_multiplier),
            dropout=float(config.lob_dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.level_encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(config.lob_encoder_layers))
        self.query_tokens = nn.Parameter(torch.empty(int(config.lob_prefix_tokens), hidden))
        self.prefix_pool = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=int(config.lob_encoder_heads),
            dropout=float(config.lob_dropout),
            batch_first=True,
        )
        self.state_projection = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(float(config.lob_dropout))
        nn.init.normal_(self.query_tokens, mean=0.0, std=float(config.initializer_range))

    def _state_reference_mid(self, initial_state_float: torch.Tensor) -> torch.Tensor:
        state = initial_state_float.to(dtype=torch.float32)
        mid = state[:, 0]
        open_mid = state[:, 4] if state.shape[1] > 4 else mid
        best_bid = state[:, 1] if state.shape[1] > 1 else mid
        best_ask = state[:, 2] if state.shape[1] > 2 else mid
        spread_mid = 0.5 * (best_bid + best_ask)
        valid_mid = torch.isfinite(mid) & (mid > 0)
        valid_open = torch.isfinite(open_mid) & (open_mid > 0)
        valid_spread = torch.isfinite(spread_mid) & (spread_mid > 0)
        mid = torch.where(valid_mid, mid, torch.where(valid_open, open_mid, spread_mid))
        mid = torch.where(valid_spread | valid_mid | valid_open, mid, torch.ones_like(mid))
        return mid.clamp_min(1e-6)

    def _state_features(self, initial_state_float: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
        state = initial_state_float.to(dtype=torch.float32)
        best_bid = state[:, 1] if state.shape[1] > 1 else mid
        best_ask = state[:, 2] if state.shape[1] > 2 else mid
        time_since_open = state[:, 3] if state.shape[1] > 3 else torch.zeros_like(mid)
        open_mid = state[:, 4] if state.shape[1] > 4 else mid
        ret_open = state[:, 5] if state.shape[1] > 5 else torch.zeros_like(mid)
        spread = torch.clamp((best_ask - best_bid) / mid, min=-0.2, max=0.2)
        time_frac = torch.clamp(time_since_open / 14400.0, min=0.0, max=1.0)
        open_rel = torch.clamp((open_mid - mid) / mid, min=-0.2, max=0.2)
        ret_open = torch.clamp(ret_open, min=-0.2, max=0.2)
        features = torch.stack([spread, time_frac, open_rel, ret_open], dim=-1)
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, lob: torch.Tensor, initial_state_float: torch.Tensor) -> torch.Tensor:
        if lob.ndim != 4 or tuple(lob.shape[1:]) != (2, 10, 2):
            raise ValueError(f"lob must have shape [batch, 2, 10, 2], got {tuple(lob.shape)}")
        if initial_state_float.ndim != 2:
            raise ValueError(
                f"initial_state_float must have shape [batch, n_state], got {tuple(initial_state_float.shape)}"
            )
        batch = int(lob.shape[0])
        lob_float = lob.to(dtype=torch.float32)
        mid = self._state_reference_mid(initial_state_float).to(device=lob.device)
        prices = lob_float[..., 0]
        volumes = lob_float[..., 1]
        valid = torch.isfinite(prices) & (prices > 0) & torch.isfinite(volumes) & (volumes >= 0)
        price_rel = (prices - mid[:, None, None]) / mid[:, None, None]
        price_rel = torch.clamp(price_rel, -float(self.config.lob_price_clip), float(self.config.lob_price_clip))
        log_volume = torch.log1p(torch.clamp(volumes, min=0.0))
        if self.config.lob_volume_clip is not None:
            log_volume = torch.clamp(log_volume, max=float(self.config.lob_volume_clip))
        features = torch.stack([price_rel, log_volume, valid.to(dtype=torch.float32)], dim=-1)
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).reshape(batch, 20, 3)

        side_ids = torch.arange(2, device=lob.device).repeat_interleave(10)
        level_ids = torch.arange(10, device=lob.device).repeat(2)
        level_tokens = (
            self.level_input(features)
            + self.side_embedding(side_ids)[None, :, :]
            + self.level_embedding(level_ids)[None, :, :]
        )
        if bool(self.config.lob_include_state):
            state_features = self._state_features(initial_state_float.to(device=lob.device), mid)
            level_tokens = level_tokens + self.state_projection(state_features).unsqueeze(1)
        level_tokens = self.level_encoder(self.dropout(level_tokens))
        queries = self.query_tokens.unsqueeze(0).expand(batch, -1, -1)
        prefix, _ = self.prefix_pool(queries, level_tokens, level_tokens, need_weights=False)
        return self.output_norm(prefix)


class OrderARWithLobPrefix(nn.Module):
    def __init__(self, config: OrderARConfig) -> None:
        super().__init__()
        self.config = config
        self.llama = LlamaForCausalLM(build_order_llama_config(config))
        self.lob_encoder = LobPrefixEncoder(config)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        lob: torch.Tensor,
        initial_state_float: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tp.Any:
        validate_input_ids(input_ids, vocab_size=int(self.config.vocab_size))
        order_embeds = self.llama.get_input_embeddings()(input_ids)
        prefix_embeds = self.lob_encoder(lob, initial_state_float).to(dtype=order_embeds.dtype)
        inputs_embeds = torch.cat([prefix_embeds, order_embeds], dim=1)
        if attention_mask is None:
            attention_mask = torch.ones(
                (input_ids.shape[0], inputs_embeds.shape[1]),
                dtype=torch.long,
                device=input_ids.device,
            )
        return self.llama(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=use_cache,
        )


def build_order_ar_model_with_lob(config: OrderARConfig) -> nn.Module:
    if bool(config.use_lob_prefix):
        return OrderARWithLobPrefix(config)
    return build_order_ar_model(config)


def validate_input_ids(input_ids: torch.Tensor, *, vocab_size: int) -> None:
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must have shape [batch, seq], got {tuple(input_ids.shape)}")
    if input_ids.numel() == 0:
        raise ValueError("input_ids must be non-empty")
    min_id = int(input_ids.min().item())
    max_id = int(input_ids.max().item())
    if min_id < 0 or max_id >= int(vocab_size):
        raise ValueError(f"input token ids must be in [0, {vocab_size}), got min={min_id}, max={max_id}")


def compute_lm_loss(
    model: LlamaForCausalLM,
    input_ids: torch.Tensor,
    *,
    vocab_size: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    validate_input_ids(input_ids, vocab_size=vocab_size)
    labels = input_ids.clone()
    outputs = model(input_ids=input_ids, labels=labels, use_cache=False)
    loss = outputs.loss
    logits = outputs.logits
    with torch.no_grad():
        shifted_logits = logits[:, :-1, :]
        shifted_labels = labels[:, 1:]
        predictions = shifted_logits.argmax(dim=-1)
        correct = (predictions == shifted_labels).to(torch.float32).sum()
        token_count = shifted_labels.numel()
        metrics = {
            "loss": float(loss.detach().item()),
            "accuracy": float((correct / max(1, token_count)).detach().item()),
            "n_tokens": float(token_count),
        }
        if float(metrics["loss"]) < 20.0:
            metrics["perplexity"] = float(torch.exp(loss.detach()).item())
        else:
            metrics["perplexity"] = float("inf")
    return loss, metrics


def build_lob_labels(
    input_ids: torch.Tensor,
    *,
    prefix_len: int,
    bos_token_id: int | None,
) -> torch.Tensor:
    ignore = torch.full(
        (input_ids.shape[0], int(prefix_len)),
        -100,
        dtype=torch.long,
        device=input_ids.device,
    )
    labels = torch.cat([ignore, input_ids.clone()], dim=1)
    if bos_token_id is not None and input_ids.shape[1] > 0:
        is_bos = input_ids[:, 0] == int(bos_token_id)
        if bool(is_bos.all().item()):
            labels[:, int(prefix_len)] = -100
    return labels


def compute_lob_lm_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    lob: torch.Tensor,
    initial_state_float: torch.Tensor,
    *,
    vocab_size: int,
    bos_token_id: int | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    validate_input_ids(input_ids, vocab_size=vocab_size)
    unwrapped = tp.cast(tp.Any, model.module if hasattr(model, "module") else model)
    prefix_len = int(unwrapped.config.lob_prefix_tokens)
    labels = build_lob_labels(input_ids, prefix_len=prefix_len, bos_token_id=bos_token_id)
    outputs = model(
        input_ids=input_ids,
        lob=lob,
        initial_state_float=initial_state_float,
        labels=labels,
        use_cache=False,
    )
    loss = outputs.loss
    logits = outputs.logits
    with torch.no_grad():
        shifted_logits = logits[:, :-1, :]
        shifted_labels = labels[:, 1:]
        target_mask = shifted_labels != -100
        predictions = shifted_logits.argmax(dim=-1)
        correct = ((predictions == shifted_labels) & target_mask).to(torch.float32).sum()
        token_count = int(target_mask.to(torch.int64).sum().item())
        metrics = {
            "loss": float(loss.detach().item()),
            "accuracy": float((correct / max(1, token_count)).detach().item()),
            "n_tokens": float(token_count),
        }
        if float(metrics["loss"]) < 20.0:
            metrics["perplexity"] = float(torch.exp(loss.detach()).item())
        else:
            metrics["perplexity"] = float("inf")
    return loss, metrics


@torch.no_grad()
def sample_next_token(
    model: LlamaForCausalLM,
    input_ids: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    codebook_size: int | None = None,
) -> torch.Tensor:
    outputs = model(input_ids=input_ids, use_cache=True)
    logits = outputs.logits[:, -1, :]
    if codebook_size is not None:
        logits = logits[:, : int(codebook_size)]
    logits = logits / max(float(temperature), 1e-6)
    if top_k is not None and int(top_k) > 0:
        values, _ = torch.topk(logits, k=min(int(top_k), logits.shape[-1]), dim=-1)
        logits = logits.masked_fill(logits < values[:, -1:].to(logits.dtype), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def order_ar_metadata(config: OrderARConfig) -> dict[str, tp.Any]:
    return {
        "order_ar_config": config.to_dict(),
        "token_id_contract": {
            "order_code_ids": [0, int(config.codebook_size) - 1],
            "pad_token_id": config.pad_token_id,
            "bos_token_id": config.bos_token_id,
            "eos_token_id": config.eos_token_id,
            "vocab_size": int(config.vocab_size),
            "note": "Raw tokenizer code ids are used directly. Special ids are reserved above the codebook range.",
        },
        "lob_prefix_contract": {
            "enabled": bool(config.use_lob_prefix),
            "prefix_tokens": int(config.lob_prefix_tokens) if bool(config.use_lob_prefix) else 0,
            "encoder_type": str(config.lob_encoder_type) if bool(config.use_lob_prefix) else None,
            "initial_lob_shape": [2, 10, 2],
            "initial_lob_side_order": ["ask", "bid"],
            "initial_lob_feature_order": ["price", "volume"],
        },
    }
