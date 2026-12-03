"""Open-anchor-only VQ order tokenizer model (encoder -> VQ -> decoder).

Identical architecture and loss math to the production vq_tokenizer2
checkpoints, with the deprecated zero-inflated time head removed: delta_time
is always decoded from the continuous reconstruction head.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

from .tokenizer_config import CONTINUOUS_FEATURES, FEATURE_ORDER, TokenizerConfig

from vector_quantize_pytorch import VectorQuantize


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)


def normalize_feature_tensor(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected features [B,T,F] or [B,F,T], got {tuple(features.shape)}")
    if features.shape[-1] == len(FEATURE_ORDER):
        return features
    if features.shape[1] == len(FEATURE_ORDER):
        return features.transpose(1, 2).contiguous()
    raise ValueError(f"Expected feature dim {len(FEATURE_ORDER)}, got {tuple(features.shape)}")


class FeatureEmbedding(nn.Module):
    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        dim = int(config.feature_embed_dim)
        self.continuous_projs = nn.ModuleList(nn.Linear(1, dim) for _ in CONTINUOUS_FEATURES)
        self.action_emb = nn.Embedding(int(config.action_vocab_size), dim)
        self.side_emb = nn.Embedding(int(config.side_vocab_size), dim)
        self.out_proj = nn.Linear(dim * len(FEATURE_ORDER), int(config.d_model))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = normalize_feature_tensor(features)
        continuous = x[..., : len(CONTINUOUS_FEATURES)].to(torch.float32)
        action = torch.round(x[..., 3]).to(torch.long).clamp(min=0, max=self.action_emb.num_embeddings - 1)
        side = torch.round(x[..., 4]).to(torch.long).clamp(min=0, max=self.side_emb.num_embeddings - 1)
        pieces = [proj(continuous[..., idx : idx + 1]) for idx, proj in enumerate(self.continuous_projs)]
        pieces.append(self.action_emb(action))
        pieces.append(self.side_emb(side))
        return self.out_proj(torch.cat(pieces, dim=-1))


class LucidrainsVectorQuantizer(nn.Module):
    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        self.codebook_size = int(config.codebook_size)
        self.latent_dim = int(config.latent_dim)
        self.vq = VectorQuantize(
            dim=self.latent_dim,
            codebook_size=self.codebook_size,
            decay=float(config.vq_decay),
            kmeans_init=bool(config.vq_kmeans_init),
            kmeans_iters=int(config.vq_kmeans_iters),
            threshold_ema_dead_code=int(config.vq_dead_code_threshold),
            commitment_weight=float(config.commitment_weight),
            codebook_diversity_loss_weight=float(config.usage_weight),
            codebook_diversity_temperature=float(config.usage_temperature),
            channel_last=True,
        )

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        quantized, indices, vq_loss, loss_breakdown = self.vq(latent, return_loss_breakdown=True)
        return {
            "indices": indices,
            "quantized": quantized,
            "raw_quantized": quantized.detach(),
            "codebook_loss": latent.new_tensor(0.0),
            "commitment_loss": loss_breakdown.commitment,
            "usage_loss": loss_breakdown.codebook_diversity,
            "vq_loss": vq_loss,
        }

    @torch.no_grad()
    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.vq.get_output_from_indices(indices.to(torch.long))


class ReconstructionHead(nn.Module):
    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        d_model = int(config.d_model)
        self.continuous = nn.Linear(d_model, len(CONTINUOUS_FEATURES))
        self.action = nn.Linear(d_model, int(config.action_vocab_size))
        self.side = nn.Linear(d_model, int(config.side_vocab_size))

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "continuous": self.continuous(hidden),
            "action_logits": self.action(hidden),
            "side_logits": self.side(hidden),
        }


class VQOrderTokenizer(nn.Module):
    def __init__(self, config: TokenizerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = FeatureEmbedding(config)
        self.pos_emb = nn.Embedding(int(config.max_seq_len), int(config.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(config.d_model),
            nhead=int(config.n_heads),
            dim_feedforward=int(config.ff_dim),
            dropout=float(config.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=int(config.d_model),
            nhead=int(config.n_heads),
            dim_feedforward=int(config.ff_dim),
            dropout=float(config.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(config.n_layers))
        self.encoder_ln = nn.LayerNorm(int(config.d_model))
        self.to_latent = nn.Linear(int(config.d_model), int(config.latent_dim))
        self.quantizer = LucidrainsVectorQuantizer(config)
        self.from_latent = nn.Linear(int(config.latent_dim), int(config.d_model))
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=int(config.n_layers))
        self.decoder_ln = nn.LayerNorm(int(config.d_model))
        self.head = ReconstructionHead(config)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def _positions(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if seq_len > int(self.config.max_seq_len):
            raise ValueError(f"seq_len={seq_len} exceeds max_seq_len={self.config.max_seq_len}")
        return torch.arange(seq_len, device=device, dtype=torch.long)

    def encode_latent(self, features: torch.Tensor) -> torch.Tensor:
        x = normalize_feature_tensor(features)
        seq_len = int(x.shape[1])
        hidden = self.embedding(x)
        hidden = hidden + self.pos_emb(self._positions(seq_len, x.device)).unsqueeze(0)
        hidden = self.encoder(hidden, mask=_causal_mask(seq_len, x.device))
        hidden = self.encoder_ln(hidden)
        return self.to_latent(hidden)

    def decode_latent(self, quantized: torch.Tensor) -> dict[str, torch.Tensor]:
        seq_len = int(quantized.shape[1])
        hidden = self.from_latent(quantized)
        hidden = hidden + self.pos_emb(self._positions(seq_len, hidden.device)).unsqueeze(0)
        hidden = self.decoder(hidden, mask=_causal_mask(seq_len, hidden.device))
        hidden = self.decoder_ln(hidden)
        return self.head(hidden)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        x = normalize_feature_tensor(features)
        latent = self.encode_latent(x)
        quantized_payload = self.quantizer(latent)
        preds = self.decode_latent(quantized_payload["quantized"])
        return {"preds": preds, "latent": latent, **quantized_payload}

    @torch.no_grad()
    def encode_codes(self, features: torch.Tensor) -> torch.Tensor:
        latent = self.encode_latent(features)
        payload = self.quantizer(latent)
        return payload["indices"].to(torch.long)

    @torch.no_grad()
    def decode_codes(self, codes: torch.Tensor) -> dict[str, torch.Tensor]:
        quantized = self.quantizer.decode_indices(codes)
        return self.decode_latent(quantized)
