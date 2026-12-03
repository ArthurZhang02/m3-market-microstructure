"""The single token-sampling implementation for order-flow AR generation.

Replaces the two divergent copies that previously existed (model.py's
sample_next_token without top_p, and cached_lob_rollout.py's _sample_logits).
Operation order matches the production _sample_logits exactly: codebook
restriction -> greedy shortcut -> temperature -> top_k -> top_p -> multinomial.
"""
from __future__ import annotations

import torch


def sample_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    codebook_size: int | None = None,
) -> torch.Tensor:
    if codebook_size is not None:
        logits = logits[:, : int(codebook_size)]
    temperature = float(temperature)
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1)
    logits = logits / max(temperature, 1e-6)
    if top_k is not None:
        values, _ = torch.topk(logits, k=min(int(top_k), logits.shape[-1]), dim=-1)
        logits = logits.masked_fill(logits < values[:, -1:].to(logits.dtype), float("-inf"))
    if float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > float(top_p)
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
