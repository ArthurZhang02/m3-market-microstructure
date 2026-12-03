"""Inference-only loader for the production open-only VQ checkpoints."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from .tokenizer_config import FEATURE_ORDER, TOKENIZER_FORMAT, TokenizerConfig
from .tokenizer_network import VQOrderTokenizer


class Tokenizer:
    def __init__(self, checkpoint, *, device="cpu"):
        self.path = str(Path(checkpoint).resolve())
        payload = torch.load(self.path, map_location="cpu", weights_only=False, mmap=True)
        config = dict(payload["model_config"])
        if config.get("format") != TOKENIZER_FORMAT:
            raise ValueError("This package expects the production vq_order_tokenizer2_open_only checkpoint")
        state = dict(payload["model_state_dict"])
        if any(key.startswith("time_head.") for key in state):
            policy = payload.get("decode_policy", {}).get("time_mode")
            weights = payload.get("train_args", {})
            if policy != "reconstruction" and (policy is not None or
                    float(weights.get("time_zero_weight", 0) or 0) > 0 or
                    float(weights.get("time_positive_weight", 0) or 0) > 0):
                raise ValueError("Deprecated zero-inflated time decoding is not supported")
            state = {key: value for key, value in state.items() if not key.startswith("time_head.")}
            config.pop("use_zero_time_head", None)
        self.config = TokenizerConfig.from_dict(config)
        self.model = VQOrderTokenizer(self.config)
        key = "quantizer.vq._codebook.initted"
        expected = self.model.state_dict().get(key)
        if key in state and expected is not None and state[key].numel() == expected.numel() == 1:
            state[key] = state[key].reshape(expected.shape)
        self.model.load_state_dict(state, strict=True, assign=True)
        self.device = torch.device(device)
        self.model.to(device=self.device, dtype=torch.float32).eval()
        self.clips = payload.get("feature_clip")
        self.clip_lower = self.clip_upper = None
        if self.clips is not None:
            names = list(self.clips["feature_order"])
            indices = [names.index(name) for name in FEATURE_ORDER[:3]]
            self.clip_lower = torch.tensor([self.clips["lower"][i] for i in indices],
                                           dtype=torch.float32, device=self.device)
            self.clip_upper = torch.tensor([self.clips["upper"][i] for i in indices],
                                           dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def encode(self, features) -> torch.Tensor:
        tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device).clone()
        if tensor.ndim != 2 or tensor.shape[1] != 5 or not 1 <= len(tensor) <= 1024:
            raise ValueError("Tokenizer input must be [T,5], T in 1..1024")
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite tokenizer features")
        if self.clip_lower is not None:
            tensor[:, :3] = torch.maximum(torch.minimum(tensor[:, :3], self.clip_upper), self.clip_lower)
        return self.model.encode_codes(tensor[None])

    @torch.inference_mode()
    def decode(self, codes) -> np.ndarray:
        tensor = torch.as_tensor(codes, dtype=torch.long, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor[None]
        if tensor.ndim != 2 or tensor.shape[0] != 1 or not 1 <= tensor.shape[1] <= 1024:
            raise ValueError("Decode a complete causal code sequence [1,T], T in 1..1024")
        if (tensor < 0).any() or (tensor >= self.config.codebook_size).any():
            raise ValueError("Decode accepts order codes only; exclude BOS/PAD/EOS")
        preds = self.model.decode_codes(tensor)
        result = torch.cat([preds["continuous"],
                            preds["action_logits"].argmax(-1)[..., None],
                            preds["side_logits"].argmax(-1)[..., None]], dim=-1)
        value = result[0].float().cpu().numpy()
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite tokenizer decode")
        return value
