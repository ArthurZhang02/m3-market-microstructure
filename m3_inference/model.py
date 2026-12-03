"""Order-flow AR models: plain Llama (order-only) and LOB-prefix variant.

Single implementation replacing the ar_model / ar_model_w_lob fork pair.
Key change vs the original: OrderARWithLobPrefix.forward() now supports
past_key_values / use_cache / logits_to_keep directly, so KV-cache serving
calls the model's own forward instead of reaching into model.llama internals
(the workaround rollout_lob/cached_lob_rollout.py had to use).

The vestigial sample_next_token helper (dead code, superseded by
orderflow.ar_model.sampling) is not ported.
"""
from __future__ import annotations

import typing as tp

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from .ar_config import OrderARConfig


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
        self.level_embedding = nn.Embedding(int(config.lob_levels), hidden)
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
            nn.Linear(3, hidden),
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
        # open_rel = (open_mid - mid) / mid duplicated ret_open_day = (mid -
        # open_mid) / open_mid (same intraday-return signal, opposite sign,
        # differs only in which price normalizes the denominator); dropped
        # in favor of keeping ret_open_day, the state's native field.
        state = initial_state_float.to(dtype=torch.float32)
        best_bid = state[:, 1] if state.shape[1] > 1 else mid
        best_ask = state[:, 2] if state.shape[1] > 2 else mid
        time_since_open = state[:, 3] if state.shape[1] > 3 else torch.zeros_like(mid)
        ret_open = state[:, 5] if state.shape[1] > 5 else torch.zeros_like(mid)
        spread = torch.clamp((best_ask - best_bid) / mid, min=-0.2, max=0.2)
        time_frac = torch.clamp(time_since_open / 14400.0, min=0.0, max=1.0)
        ret_open = torch.clamp(ret_open, min=-0.2, max=0.2)
        features = torch.stack([spread, time_frac, ret_open], dim=-1)
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, lob: torch.Tensor, initial_state_float: torch.Tensor) -> torch.Tensor:
        levels = int(self.config.lob_levels)
        if lob.ndim != 4 or tuple(lob.shape[1:]) != (2, levels, 2):
            raise ValueError(f"lob must have shape [batch, 2, {levels}, 2], got {tuple(lob.shape)}")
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
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).reshape(batch, 2 * levels, 3)

        side_ids = torch.arange(2, device=lob.device).repeat_interleave(levels)
        level_ids = torch.arange(levels, device=lob.device).repeat(2)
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
        lob: torch.Tensor | None = None,
        initial_state_float: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values: tp.Any | None = None,
        logits_to_keep: int = 0,
    ) -> tp.Any:
        """Prefill/training when past_key_values is None (LOB prefix encoded
        and prepended if lob is given); incremental decode step when
        past_key_values is provided (the prefix is already in the cache)."""
        validate_input_ids(input_ids, vocab_size=int(self.config.vocab_size))
        if past_key_values is not None:
            return self.llama(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
            )
        order_embeds = self.llama.get_input_embeddings()(input_ids)
        if lob is not None:
            if initial_state_float is None:
                raise ValueError("initial_state_float is required when lob is provided")
            prefix_embeds = self.lob_encoder(lob, initial_state_float).to(dtype=order_embeds.dtype)
            inputs_embeds = torch.cat([prefix_embeds, order_embeds], dim=1)
        else:
            inputs_embeds = order_embeds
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
            logits_to_keep=logits_to_keep,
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


class M3Model:
    """Checkpoint -> re-encode pending physical orders -> generate -> decode.

    The AR cache lives for one round. A changed LOB or shifted VQ position
    requires fresh prefill on the next round.
    """

    def __init__(self, checkpoint, tokenizer_checkpoint, *, device="cpu",
                 dtype="float32", temperature=1.0, top_k=None, top_p=1.0, seed=42):
        from pathlib import Path
        from .tokenizer import Tokenizer
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("dtype must be float32, float16 or bfloat16")
        self.autocast_dtype = getattr(torch, dtype) if self.device.type == "cuda" and dtype != "float32" else None
        if temperature < 0 or not 0 < top_p <= 1 or (top_k is not None and top_k <= 0):
            raise ValueError("Invalid temperature/top_p/top_k")
        self.temperature, self.top_k, self.top_p = float(temperature), top_k, float(top_p)
        torch.manual_seed(seed)
        self.checkpoint = str(Path(checkpoint).resolve())
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        self.config = OrderARConfig.from_dict(payload["ar_config"])
        if not self.config.use_lob_prefix or self.config.lob_levels != 100:
            raise ValueError("A 100-level LOB-prefix AR checkpoint is required")
        if self.config.max_position_embeddings < 1024 + 1 + self.config.lob_prefix_tokens:
            raise ValueError("Checkpoint has insufficient positional capacity")
        self.ar = build_order_ar_model_with_lob(self.config)
        self.ar.load_state_dict(payload["model_state_dict"], strict=True, assign=True)
        self.ar.to(device=self.device, dtype=torch.float32).eval()
        self.tokenizer = Tokenizer(tokenizer_checkpoint, device=self.device)
        if self.tokenizer.config.codebook_size != self.config.codebook_size:
            raise ValueError("AR and tokenizer codebook sizes differ")

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype,
                              enabled=self.autocast_dtype is not None)

    @torch.inference_mode()
    def predict(self, lob, state, pending, *, open_mid, k):
        import numpy as np
        from .legalize import legalize_features
        from .sampling import sample_logits
        from .schema import Order, WINDOW, validate_k
        validate_k(k)
        if len(pending) != WINDOW - k:
            raise ValueError("pending length must be exactly 1024-k")
        features = np.asarray([[order.price_int / 1_000_000 / float(open_mid) - 1,
                               np.log1p(order.volume), order.delta_time_seconds,
                               int(order.action == "ADD"), int(order.side == "B")]
                              for order in pending], dtype=np.float32)
        # VQ positions restart at zero after every window shift.
        context = self.tokenizer.encode(features)
        if self.config.bos_token_id is None:
            raise ValueError("Production AR checkpoint must define BOS")
        bos = torch.full((1, 1), self.config.bos_token_id, dtype=torch.long, device=self.device)
        inputs = torch.cat([bos, context], dim=1)
        lob_tensor = torch.as_tensor(lob, dtype=torch.float32, device=self.device)[None]
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
        mask = torch.ones((1, inputs.shape[1] + self.config.lob_prefix_tokens),
                          dtype=torch.long, device=self.device)
        with self._autocast():
            output = self.ar(input_ids=inputs, lob=lob_tensor, initial_state_float=state_tensor,
                             attention_mask=mask, use_cache=True, logits_to_keep=1)
        cache, logits = output.past_key_values, output.logits[:, -1]
        generated = []
        for index in range(k):
            token = sample_logits(logits, temperature=self.temperature, top_k=self.top_k,
                                  top_p=self.top_p, codebook_size=self.config.codebook_size)
            generated.append(token)
            if index + 1 < k:
                mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype, device=self.device)], dim=1)
                with self._autocast():
                    output = self.ar(input_ids=token[:, None], past_key_values=cache,
                                     attention_mask=mask, use_cache=True, logits_to_keep=1)
                cache, logits = output.past_key_values, output.logits[:, -1]
        all_codes = torch.cat([context, torch.stack(generated, dim=1)], dim=1)
        # Decode all 1024 codes causally, then select only the new tail.
        # Reconstructed prompt orders never replace the original pending orders.
        decoded = self.tokenizer.decode(all_codes)[len(pending):]
        orders = legalize_features(decoded, initial_mid_price=float(state[0]),
                                   open_mid_price=float(open_mid), price_anchor="open")
        return [Order(float(orders.delta_time_seconds[i]),
                      "ADD" if orders.action[i] else "CANCEL",
                      "B" if orders.side[i] else "S",
                      int(round(float(orders.price[i]) * 100)) * 10000,
                      int(orders.volume[i]), "generated") for i in range(k)]
