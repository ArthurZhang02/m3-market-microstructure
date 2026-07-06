from __future__ import annotations

from dataclasses import dataclass
import typing as tp


AR_MODEL_FORMAT = "vq_order_llama_ar"
AR_MODEL_VERSION = 1


@dataclass
class OrderARConfig:
    version: int = AR_MODEL_VERSION
    codebook_size: int = 8192
    num_special_tokens: int = 3

    hidden_size: int = 512
    intermediate_size: int = 2048
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False

    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    use_lob_prefix: bool = False
    lob_prefix_tokens: int = 8
    lob_encoder_type: str = "level_transformer"
    lob_encoder_layers: int = 2
    lob_encoder_heads: int = 4
    lob_encoder_ff_multiplier: int = 4
    lob_price_clip: float = 0.2
    lob_volume_clip: float | None = None
    lob_dropout: float = 0.0
    lob_include_state: bool = True
    tick_size: float = 0.01

    def __post_init__(self) -> None:
        if int(self.codebook_size) <= 1:
            raise ValueError("codebook_size must be greater than 1")
        if int(self.num_special_tokens) < 0:
            raise ValueError("num_special_tokens must be non-negative")
        if int(self.hidden_size) <= 0:
            raise ValueError("hidden_size must be positive")
        if int(self.intermediate_size) <= 0:
            raise ValueError("intermediate_size must be positive")
        if int(self.num_hidden_layers) <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if int(self.num_attention_heads) <= 0:
            raise ValueError("num_attention_heads must be positive")
        if int(self.hidden_size) % int(self.num_attention_heads) != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_key_value_heads is None:
            self.num_key_value_heads = int(self.num_attention_heads)
        if int(self.num_key_value_heads) <= 0:
            raise ValueError("num_key_value_heads must be positive")
        if int(self.num_attention_heads) % int(self.num_key_value_heads) != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if int(self.max_position_embeddings) <= 0:
            raise ValueError("max_position_embeddings must be positive")
        if float(self.rms_norm_eps) <= 0.0:
            raise ValueError("rms_norm_eps must be positive")
        if float(self.rope_theta) <= 0.0:
            raise ValueError("rope_theta must be positive")
        if float(self.attention_dropout) < 0.0:
            raise ValueError("attention_dropout must be non-negative")
        if int(self.num_special_tokens) >= 3:
            if self.pad_token_id is None:
                self.pad_token_id = int(self.codebook_size)
            if self.bos_token_id is None:
                self.bos_token_id = int(self.codebook_size) + 1
            if self.eos_token_id is None:
                self.eos_token_id = int(self.codebook_size) + 2
        self._validate_special_token(self.pad_token_id, "pad_token_id")
        self._validate_special_token(self.bos_token_id, "bos_token_id")
        self._validate_special_token(self.eos_token_id, "eos_token_id")
        if int(self.lob_prefix_tokens) <= 0:
            raise ValueError("lob_prefix_tokens must be positive")
        if str(self.lob_encoder_type) != "level_transformer":
            raise ValueError("Only lob_encoder_type='level_transformer' is implemented")
        if int(self.lob_encoder_layers) <= 0:
            raise ValueError("lob_encoder_layers must be positive")
        if int(self.lob_encoder_heads) <= 0:
            raise ValueError("lob_encoder_heads must be positive")
        if int(self.hidden_size) % int(self.lob_encoder_heads) != 0:
            raise ValueError("hidden_size must be divisible by lob_encoder_heads")
        if int(self.lob_encoder_ff_multiplier) <= 0:
            raise ValueError("lob_encoder_ff_multiplier must be positive")
        if float(self.lob_price_clip) <= 0.0:
            raise ValueError("lob_price_clip must be positive")
        if self.lob_volume_clip is not None and float(self.lob_volume_clip) <= 0.0:
            raise ValueError("lob_volume_clip must be positive when provided")
        if float(self.lob_dropout) < 0.0:
            raise ValueError("lob_dropout must be non-negative")
        if float(self.tick_size) <= 0.0:
            raise ValueError("tick_size must be positive")

    @property
    def vocab_size(self) -> int:
        return int(self.codebook_size) + int(self.num_special_tokens)

    @property
    def n_params_approx(self) -> int:
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        vocab = int(self.vocab_size)
        embeddings = vocab * hidden
        attention = 4 * hidden * hidden
        mlp = 3 * hidden * inter
        norms = 2 * hidden
        layers = int(self.num_hidden_layers) * (attention + mlp + norms)
        lm_head = 0 if bool(self.tie_word_embeddings) else vocab * hidden
        lob = 0
        if bool(self.use_lob_prefix):
            lob_input = 3 * hidden + 2 * hidden + 10 * hidden
            lob_transformer = int(self.lob_encoder_layers) * (
                4 * hidden * hidden + 2 * hidden * hidden * int(self.lob_encoder_ff_multiplier)
            )
            lob_pool = 4 * hidden * hidden + int(self.lob_prefix_tokens) * hidden
            lob_state = 4 * hidden if bool(self.lob_include_state) else 0
            lob = lob_input + lob_transformer + lob_pool + lob_state
        return int(embeddings + layers + lm_head + lob)

    def _validate_special_token(self, value: int | None, name: str) -> None:
        if value is None:
            return
        if not 0 <= int(value) < self.vocab_size:
            raise ValueError(f"{name}={value} must be in [0, {self.vocab_size})")
        if int(value) < int(self.codebook_size):
            raise ValueError(
                f"{name}={value} overlaps with tokenizer code ids [0, {self.codebook_size})"
            )

    def to_dict(self) -> dict[str, tp.Any]:
        return {
            "version": int(self.version),
            "format": AR_MODEL_FORMAT,
            "codebook_size": int(self.codebook_size),
            "num_special_tokens": int(self.num_special_tokens),
            "vocab_size": int(self.vocab_size),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_hidden_layers": int(self.num_hidden_layers),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads or self.num_attention_heads),
            "max_position_embeddings": int(self.max_position_embeddings),
            "rms_norm_eps": float(self.rms_norm_eps),
            "rope_theta": float(self.rope_theta),
            "attention_dropout": float(self.attention_dropout),
            "initializer_range": float(self.initializer_range),
            "tie_word_embeddings": bool(self.tie_word_embeddings),
            "pad_token_id": None if self.pad_token_id is None else int(self.pad_token_id),
            "bos_token_id": None if self.bos_token_id is None else int(self.bos_token_id),
            "eos_token_id": None if self.eos_token_id is None else int(self.eos_token_id),
            "use_lob_prefix": bool(self.use_lob_prefix),
            "lob_prefix_tokens": int(self.lob_prefix_tokens),
            "lob_encoder_type": str(self.lob_encoder_type),
            "lob_encoder_layers": int(self.lob_encoder_layers),
            "lob_encoder_heads": int(self.lob_encoder_heads),
            "lob_encoder_ff_multiplier": int(self.lob_encoder_ff_multiplier),
            "lob_price_clip": float(self.lob_price_clip),
            "lob_volume_clip": None if self.lob_volume_clip is None else float(self.lob_volume_clip),
            "lob_dropout": float(self.lob_dropout),
            "lob_include_state": bool(self.lob_include_state),
            "tick_size": float(self.tick_size),
        }

    @classmethod
    def from_dict(cls, payload: tp.Mapping[str, tp.Any]) -> "OrderARConfig":
        return cls(
            version=int(payload.get("version", AR_MODEL_VERSION)),
            codebook_size=int(payload.get("codebook_size", 8192)),
            num_special_tokens=int(payload.get("num_special_tokens", 3)),
            hidden_size=int(payload.get("hidden_size", 512)),
            intermediate_size=int(payload.get("intermediate_size", 2048)),
            num_hidden_layers=int(payload.get("num_hidden_layers", 8)),
            num_attention_heads=int(payload.get("num_attention_heads", 8)),
            num_key_value_heads=(
                None
                if payload.get("num_key_value_heads") is None
                else int(payload["num_key_value_heads"])
            ),
            max_position_embeddings=int(payload.get("max_position_embeddings", 4096)),
            rms_norm_eps=float(payload.get("rms_norm_eps", 1e-5)),
            rope_theta=float(payload.get("rope_theta", 10000.0)),
            attention_dropout=float(payload.get("attention_dropout", 0.0)),
            initializer_range=float(payload.get("initializer_range", 0.02)),
            tie_word_embeddings=bool(payload.get("tie_word_embeddings", False)),
            pad_token_id=(
                None if payload.get("pad_token_id") is None else int(payload["pad_token_id"])
            ),
            bos_token_id=(
                None if payload.get("bos_token_id") is None else int(payload["bos_token_id"])
            ),
            eos_token_id=(
                None if payload.get("eos_token_id") is None else int(payload["eos_token_id"])
            ),
            use_lob_prefix=bool(payload.get("use_lob_prefix", False)),
            lob_prefix_tokens=int(payload.get("lob_prefix_tokens", 8)),
            lob_encoder_type=str(payload.get("lob_encoder_type", "level_transformer")),
            lob_encoder_layers=int(payload.get("lob_encoder_layers", 2)),
            lob_encoder_heads=int(payload.get("lob_encoder_heads", 4)),
            lob_encoder_ff_multiplier=int(payload.get("lob_encoder_ff_multiplier", 4)),
            lob_price_clip=float(payload.get("lob_price_clip", 0.2)),
            lob_volume_clip=(
                None if payload.get("lob_volume_clip") is None else float(payload["lob_volume_clip"])
            ),
            lob_dropout=float(payload.get("lob_dropout", 0.0)),
            lob_include_state=bool(payload.get("lob_include_state", True)),
            tick_size=float(payload.get("tick_size", 0.01)),
        )


MODEL_CONFIGS: dict[str, dict[str, int]] = {
    # Parameter counts below assume codebook_size=16384, num_special_tokens=3,
    # untied input/output embeddings, and the n_params_approx formula above.
    # tiny: 4.98M params
    "tiny": {
        "hidden_size": 128,
        "intermediate_size": 512,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
    },
    # small: 14.69M params
    "small": {
        "hidden_size": 256,
        "intermediate_size": 1024,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
    },
    # base: 50.34M params
    "base": {
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
    },
    # large: 302.03M params
    "large": {
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
    },
    # xlarge: 1079.08M params
    "xlarge": {
        "hidden_size": 2048,
        "intermediate_size": 5504,
        "num_hidden_layers": 20,
        "num_attention_heads": 16,
    },
}


def get_order_ar_config(model_size: str = "small", **overrides: tp.Any) -> OrderARConfig:
    if model_size not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model_size={model_size!r}; choose from {sorted(MODEL_CONFIGS)}")
    kwargs: dict[str, tp.Any] = dict(MODEL_CONFIGS[model_size])
    kwargs.update(overrides)
    return OrderARConfig(**kwargs)
