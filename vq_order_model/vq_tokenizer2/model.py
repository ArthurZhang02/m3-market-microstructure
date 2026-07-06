from __future__ import annotations

from pathlib import Path
import sys
import typing as tp

import torch
from torch import nn
import torch.nn.functional as F

from vq_order_model.vq_tokenizer2.config import CONTINUOUS_FEATURES, FEATURE_ORDER, Tokenizer2Config

try:
    from vector_quantize_pytorch import VectorQuantize
except ImportError:  # pragma: no cover
    LOCAL_VQ_PATH = Path("/home/dataset-local/lucidrains-vector-quantize-pytorch")
    if LOCAL_VQ_PATH.exists() and str(LOCAL_VQ_PATH) not in sys.path:
        sys.path.insert(0, str(LOCAL_VQ_PATH))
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
    def __init__(self, config: Tokenizer2Config) -> None:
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
    def __init__(self, config: Tokenizer2Config) -> None:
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
    def __init__(self, config: Tokenizer2Config) -> None:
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


class ZeroInflatedTimeHead(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = int(hidden_dim or d_model)
        self.net = nn.Sequential(nn.Linear(int(d_model), hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.net(hidden)
        return {
            "zero_logit": out[..., 0],
            "positive_delta_time": F.softplus(out[..., 1]),
        }


class OpenOnlyVQOrderTokenizer(nn.Module):
    def __init__(self, config: Tokenizer2Config) -> None:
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
        self.time_head = ZeroInflatedTimeHead(int(config.d_model)) if bool(config.use_zero_time_head) else None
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
        preds = self.head(hidden)
        if self.time_head is not None:
            preds["time"] = self.time_head(hidden)
        return preds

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


TickAwareVQOrderTokenizer = OpenOnlyVQOrderTokenizer


def tick_losses(
    *,
    pred_cont: torch.Tensor,
    target_cont: torch.Tensor,
    state: torch.Tensor,
    tick_size: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    open_mid = state[:, 1].to(dtype=pred_cont.dtype).view(-1, 1)
    true_relative_open = target_cont[..., 0]
    true_price = open_mid * (1.0 + true_relative_open)
    true_tick = torch.round(true_price / float(tick_size))
    pred_open_price = open_mid * (1.0 + pred_cont[..., 0])
    pred_open_tick = pred_open_price / float(tick_size)
    diff = pred_open_tick - true_tick
    open_tick_loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=1.0)
    with torch.no_grad():
        abs_diff = diff.abs()
        metrics = {
            "open_tick_mae": float(abs_diff.mean().detach().item()),
            "open_exact_tick_rate": float((abs_diff < 0.5).to(torch.float32).mean().detach().item()),
            "open_within_1_tick_rate": float((abs_diff <= 1.0).to(torch.float32).mean().detach().item()),
        }
    return open_tick_loss, metrics


def time_losses(
    *,
    preds: dict[str, torch.Tensor],
    target_cont: torch.Tensor,
    zero_eps: float,
    zero_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    true_dt = target_cont[..., 2]
    reconstructed_dt = preds["continuous"][..., 2].to(torch.float32)
    if "time" not in preds:
        zero_mask = true_dt <= float(zero_eps)
        decoded_dt = reconstructed_dt
        metrics = {
            "time_zero_bce": 0.0,
            "time_positive_smooth_l1": 0.0,
            "time_zero_acc": float(((decoded_dt <= float(zero_eps)) == zero_mask).to(torch.float32).mean().detach().item()),
            "time_zero_rate_pred": float((decoded_dt <= float(zero_eps)).to(torch.float32).mean().detach().item()),
            "time_zero_rate_true": float(zero_mask.to(torch.float32).mean().detach().item()),
            "time_decoded_mae": float((decoded_dt - true_dt).abs().mean().detach().item()),
        }
        return reconstructed_dt.new_tensor(0.0), reconstructed_dt.new_tensor(0.0), metrics

    zero_target = (true_dt <= float(zero_eps)).to(torch.float32)
    zero_logit = preds["time"]["zero_logit"].to(torch.float32)
    positive_dt = preds["time"]["positive_delta_time"].to(torch.float32)
    zero_loss = F.binary_cross_entropy_with_logits(zero_logit, zero_target)
    pos_mask = zero_target < 0.5
    positive_loss = zero_logit.new_tensor(0.0)
    if bool(pos_mask.any()):
        positive_loss = F.smooth_l1_loss(positive_dt[pos_mask], true_dt[pos_mask], beta=0.01)
    with torch.no_grad():
        zero_prob = torch.sigmoid(zero_logit)
        hard_zero = zero_prob >= float(zero_threshold)
        pred_dt = torch.where(hard_zero, torch.zeros_like(positive_dt), positive_dt)
        metrics = {
            "time_zero_bce": float(zero_loss.detach().item()),
            "time_positive_smooth_l1": float(positive_loss.detach().item()),
            "time_zero_acc": float((hard_zero == (zero_target > 0.5)).to(torch.float32).mean().detach().item()),
            "time_zero_rate_pred": float(hard_zero.to(torch.float32).mean().detach().item()),
            "time_zero_rate_true": float(zero_target.mean().detach().item()),
            "time_decoded_mae": float((pred_dt - true_dt).abs().mean().detach().item()),
        }
    return zero_loss, positive_loss, metrics


def compute_losses(
    model: nn.Module,
    features: torch.Tensor,
    state: torch.Tensor,
    *,
    tick_size: float,
    time_zero_eps: float,
    time_zero_threshold: float,
    open_tick_weight: float,
    time_zero_weight: float,
    time_positive_weight: float,
    return_indices: bool = False,
) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    unwrapped = model.module if hasattr(model, "module") else model
    config: Tokenizer2Config = unwrapped.config
    x = normalize_feature_tensor(features)
    outputs = model(x)
    preds: dict[str, torch.Tensor] = outputs["preds"]
    target_cont = x[..., : len(CONTINUOUS_FEATURES)].to(torch.float32)
    target_action = torch.round(x[..., 3]).to(torch.long)
    target_side = torch.round(x[..., 4]).to(torch.long)
    pred_cont = preds["continuous"].to(torch.float32)

    cont_sq_error = (pred_cont - target_cont).pow(2)
    cont_unweighted_mse = cont_sq_error.mean()
    cont_weights = torch.as_tensor(config.continuous_loss_weights, dtype=cont_sq_error.dtype, device=cont_sq_error.device)
    cont_loss = (cont_sq_error * cont_weights.view(1, 1, -1)).mean()

    price_mean_loss = (pred_cont[..., 0].mean() - target_cont[..., 0].mean()).pow(2)
    price_std_loss = (pred_cont[..., 0].std(unbiased=False) - target_cont[..., 0].std(unbiased=False)).pow(2)
    action_loss = F.cross_entropy(preds["action_logits"].reshape(-1, int(config.action_vocab_size)), target_action.reshape(-1))
    side_loss = F.cross_entropy(preds["side_logits"].reshape(-1, int(config.side_vocab_size)), target_side.reshape(-1))
    open_tick_loss, tick_metrics = tick_losses(
        pred_cont=pred_cont,
        target_cont=target_cont,
        state=state,
        tick_size=float(tick_size),
    )
    if (float(time_zero_weight) > 0.0 or float(time_positive_weight) > 0.0) and "time" not in preds:
        raise ValueError("time loss weights are positive but config.use_zero_time_head is false")
    time_zero_loss, time_positive_loss, time_metrics = time_losses(
        preds=preds,
        target_cont=target_cont,
        zero_eps=float(time_zero_eps),
        zero_threshold=float(time_zero_threshold),
    )

    codebook_loss = outputs["codebook_loss"]
    commitment_loss = outputs["commitment_loss"]
    usage_loss = outputs["usage_loss"]
    vq_loss = outputs["vq_loss"]
    total = (
        float(config.recon_continuous_weight) * cont_loss
        + float(config.price_mean_weight) * price_mean_loss
        + float(config.price_std_weight) * price_std_loss
        + float(config.recon_action_weight) * action_loss
        + float(config.recon_side_weight) * side_loss
        + float(config.codebook_weight) * codebook_loss
        + vq_loss
        + float(open_tick_weight) * open_tick_loss
        + float(time_zero_weight) * time_zero_loss
        + float(time_positive_weight) * time_positive_loss
    )

    with torch.no_grad():
        action_acc = (preds["action_logits"].argmax(dim=-1) == target_action).to(torch.float32).mean()
        side_acc = (preds["side_logits"].argmax(dim=-1) == target_side).to(torch.float32).mean()
        indices: torch.Tensor = outputs["indices"]
        counts = torch.bincount(indices.reshape(-1), minlength=int(config.codebook_size)).to(torch.float32)
        used = (counts > 0).sum().to(torch.float32)
        probs = counts / counts.sum().clamp_min(1.0)
        entropy = -(probs[probs > 0] * probs[probs > 0].log()).sum()
        cont_mae = (pred_cont - target_cont).abs().mean(dim=(0, 1))
        cont_bias = (pred_cont - target_cont).mean(dim=(0, 1))
        pred_cont_std = pred_cont.std(dim=(0, 1), unbiased=False)
        target_cont_std = target_cont.std(dim=(0, 1), unbiased=False)
        std_ratio = pred_cont_std / target_cont_std.clamp_min(1e-8)
        metrics = {
            "loss": float(total.detach().item()),
            "continuous_mse": float(cont_unweighted_mse.detach().item()),
            "continuous_weighted_mse": float(cont_loss.detach().item()),
            "price_mean_loss": float(price_mean_loss.detach().item()),
            "price_std_loss": float(price_std_loss.detach().item()),
            "action_ce": float(action_loss.detach().item()),
            "side_ce": float(side_loss.detach().item()),
            "codebook_loss": float(codebook_loss.detach().item()),
            "commitment_loss": float(commitment_loss.detach().item()),
            "usage_loss": float(usage_loss.detach().item()),
            "vq_loss": float(vq_loss.detach().item()),
            "action_acc": float(action_acc.detach().item()),
            "side_acc": float(side_acc.detach().item()),
            "microbatch_code_usage": float(used.detach().item()),
            "code_perplexity": float(entropy.exp().detach().item()),
            "open_tick_loss": float(open_tick_loss.detach().item()),
        }
        metrics.update(tick_metrics)
        metrics.update(time_metrics)
        for index, name in enumerate(CONTINUOUS_FEATURES):
            metrics[f"mae_{name}"] = float(cont_mae[index].detach().item())
            metrics[f"bias_{name}"] = float(cont_bias[index].detach().item())
            metrics[f"std_ratio_{name}"] = float(std_ratio[index].detach().item())
    if return_indices:
        return total, metrics, outputs["indices"].detach()
    return total, metrics
