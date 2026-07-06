from __future__ import annotations

from dataclasses import dataclass, field
import typing as tp


TOKENIZER2_FORMAT = "vq_order_tokenizer2_open_only"
TOKENIZER2_VERSION = 1
PRICE_MODE_OPEN_ONLY = "open_only"

FEATURE_ORDER: tuple[str, ...] = (
    "relative_open_price",
    "log_volume",
    "delta_time_seconds",
    "action",
    "side",
)
CONTINUOUS_FEATURES: tuple[str, ...] = FEATURE_ORDER[:3]
CATEGORICAL_FEATURES: tuple[str, ...] = FEATURE_ORDER[3:]

SOURCE_WINDOW_FEATURE_ORDER: tuple[str, ...] = (
    "relative_mid_price",
    "relative_open_price",
    "log_volume",
    "delta_time_seconds",
    "action",
    "side",
)
SOURCE_TO_TOKENIZER2_INDICES: tuple[int, ...] = (1, 2, 3, 4, 5)


@dataclass
class Tokenizer2Config:
    version: int = TOKENIZER2_VERSION
    format: str = TOKENIZER2_FORMAT
    price_mode: str = PRICE_MODE_OPEN_ONLY
    feature_order: tuple[str, ...] = field(default_factory=lambda: FEATURE_ORDER)
    continuous_features: tuple[str, ...] = field(default_factory=lambda: CONTINUOUS_FEATURES)
    categorical_features: tuple[str, ...] = field(default_factory=lambda: CATEGORICAL_FEATURES)
    source_window_feature_order: tuple[str, ...] = field(default_factory=lambda: SOURCE_WINDOW_FEATURE_ORDER)
    source_to_tokenizer2_indices: tuple[int, ...] = field(default_factory=lambda: SOURCE_TO_TOKENIZER2_INDICES)

    seq_len: int = 1024
    action_vocab_size: int = 2
    side_vocab_size: int = 2
    feature_embed_dim: int = 64

    d_model: int = 256
    ff_dim: int = 1024
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.1
    max_seq_len: int = 4096

    latent_dim: int = 128
    codebook_size: int = 8192
    vq_decay: float = 0.99
    vq_kmeans_init: bool = True
    vq_kmeans_iters: int = 10
    vq_dead_code_threshold: int = 2

    recon_continuous_weight: float = 1.0
    continuous_loss_weights: tuple[float, ...] = (100.0, 1.0, 1.0)
    price_mean_weight: float = 25.0
    price_std_weight: float = 100.0
    recon_action_weight: float = 1.0
    recon_side_weight: float = 1.0
    codebook_weight: float = 0.0
    commitment_weight: float = 0.25
    usage_weight: float = 0.0
    usage_temperature: float = 1.0
    use_zero_time_head: bool = False

    def __post_init__(self) -> None:
        if self.price_mode != PRICE_MODE_OPEN_ONLY:
            raise ValueError(f"vq_tokenizer2 currently supports only price_mode={PRICE_MODE_OPEN_ONLY!r}")
        if tuple(self.feature_order) != FEATURE_ORDER:
            raise ValueError(f"feature_order must be {FEATURE_ORDER}, got {self.feature_order}")
        if tuple(self.continuous_features) != CONTINUOUS_FEATURES:
            raise ValueError(f"continuous_features must be {CONTINUOUS_FEATURES}, got {self.continuous_features}")
        if tuple(self.categorical_features) != CATEGORICAL_FEATURES:
            raise ValueError(f"categorical_features must be {CATEGORICAL_FEATURES}, got {self.categorical_features}")
        if len(self.continuous_loss_weights) != len(CONTINUOUS_FEATURES):
            raise ValueError(
                f"continuous_loss_weights must have {len(CONTINUOUS_FEATURES)} values, "
                f"got {self.continuous_loss_weights}"
            )
        if any(float(weight) < 0.0 for weight in self.continuous_loss_weights):
            raise ValueError("continuous_loss_weights must be non-negative")
        if self.seq_len <= 0 or self.max_seq_len < self.seq_len:
            raise ValueError("invalid seq_len/max_seq_len")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be positive and divisible by n_heads")
        if self.latent_dim <= 0 or self.codebook_size <= 1:
            raise ValueError("invalid latent_dim/codebook_size")

    @property
    def n_features(self) -> int:
        return len(self.feature_order)

    @property
    def n_continuous(self) -> int:
        return len(self.continuous_features)

    @property
    def n_params_approx(self) -> int:
        embed = (
            self.n_continuous * (self.feature_embed_dim + self.feature_embed_dim)
            + self.action_vocab_size * self.feature_embed_dim
            + self.side_vocab_size * self.feature_embed_dim
            + self.feature_embed_dim * self.n_features * self.d_model
        )
        transformer_per_layer = 4 * self.d_model * self.d_model + 2 * self.d_model * self.ff_dim
        encoder_decoder = 2 * self.n_layers * transformer_per_layer
        vq = self.codebook_size * self.latent_dim + self.d_model * self.latent_dim * 2
        heads = self.d_model * (self.n_continuous + self.action_vocab_size + self.side_vocab_size)
        time_head = (self.d_model * self.d_model + self.d_model * 2) if self.use_zero_time_head else 0
        return int(embed + encoder_decoder + vq + heads + time_head)

    def to_dict(self) -> dict[str, tp.Any]:
        return {
            "version": int(self.version),
            "format": str(self.format),
            "price_mode": str(self.price_mode),
            "feature_order": list(self.feature_order),
            "continuous_features": list(self.continuous_features),
            "categorical_features": list(self.categorical_features),
            "source_window_feature_order": list(self.source_window_feature_order),
            "source_to_tokenizer2_indices": [int(item) for item in self.source_to_tokenizer2_indices],
            "seq_len": int(self.seq_len),
            "action_vocab_size": int(self.action_vocab_size),
            "side_vocab_size": int(self.side_vocab_size),
            "feature_embed_dim": int(self.feature_embed_dim),
            "d_model": int(self.d_model),
            "ff_dim": int(self.ff_dim),
            "n_layers": int(self.n_layers),
            "n_heads": int(self.n_heads),
            "dropout": float(self.dropout),
            "max_seq_len": int(self.max_seq_len),
            "latent_dim": int(self.latent_dim),
            "codebook_size": int(self.codebook_size),
            "vq_decay": float(self.vq_decay),
            "vq_kmeans_init": bool(self.vq_kmeans_init),
            "vq_kmeans_iters": int(self.vq_kmeans_iters),
            "vq_dead_code_threshold": int(self.vq_dead_code_threshold),
            "recon_continuous_weight": float(self.recon_continuous_weight),
            "continuous_loss_weights": [float(item) for item in self.continuous_loss_weights],
            "price_mean_weight": float(self.price_mean_weight),
            "price_std_weight": float(self.price_std_weight),
            "recon_action_weight": float(self.recon_action_weight),
            "recon_side_weight": float(self.recon_side_weight),
            "codebook_weight": float(self.codebook_weight),
            "commitment_weight": float(self.commitment_weight),
            "usage_weight": float(self.usage_weight),
            "usage_temperature": float(self.usage_temperature),
            "use_zero_time_head": bool(self.use_zero_time_head),
        }

    @classmethod
    def from_dict(cls, payload: tp.Mapping[str, tp.Any]) -> "Tokenizer2Config":
        return cls(
            version=int(payload.get("version", TOKENIZER2_VERSION)),
            format=str(payload.get("format", TOKENIZER2_FORMAT)),
            price_mode=str(payload.get("price_mode", PRICE_MODE_OPEN_ONLY)),
            feature_order=tuple(str(item) for item in payload.get("feature_order", FEATURE_ORDER)),
            continuous_features=tuple(str(item) for item in payload.get("continuous_features", CONTINUOUS_FEATURES)),
            categorical_features=tuple(str(item) for item in payload.get("categorical_features", CATEGORICAL_FEATURES)),
            source_window_feature_order=tuple(
                str(item) for item in payload.get("source_window_feature_order", SOURCE_WINDOW_FEATURE_ORDER)
            ),
            source_to_tokenizer2_indices=tuple(
                int(item) for item in payload.get("source_to_tokenizer2_indices", SOURCE_TO_TOKENIZER2_INDICES)
            ),
            seq_len=int(payload.get("seq_len", 1024)),
            action_vocab_size=int(payload.get("action_vocab_size", 2)),
            side_vocab_size=int(payload.get("side_vocab_size", 2)),
            feature_embed_dim=int(payload.get("feature_embed_dim", 64)),
            d_model=int(payload.get("d_model", 256)),
            ff_dim=int(payload.get("ff_dim", 1024)),
            n_layers=int(payload.get("n_layers", 3)),
            n_heads=int(payload.get("n_heads", 4)),
            dropout=float(payload.get("dropout", 0.1)),
            max_seq_len=int(payload.get("max_seq_len", 4096)),
            latent_dim=int(payload.get("latent_dim", 128)),
            codebook_size=int(payload.get("codebook_size", 8192)),
            vq_decay=float(payload.get("vq_decay", 0.99)),
            vq_kmeans_init=bool(payload.get("vq_kmeans_init", True)),
            vq_kmeans_iters=int(payload.get("vq_kmeans_iters", 10)),
            vq_dead_code_threshold=int(payload.get("vq_dead_code_threshold", 2)),
            recon_continuous_weight=float(payload.get("recon_continuous_weight", 1.0)),
            continuous_loss_weights=tuple(float(item) for item in payload.get("continuous_loss_weights", (100, 1, 1))),
            price_mean_weight=float(payload.get("price_mean_weight", 25.0)),
            price_std_weight=float(payload.get("price_std_weight", 100.0)),
            recon_action_weight=float(payload.get("recon_action_weight", 1.0)),
            recon_side_weight=float(payload.get("recon_side_weight", 1.0)),
            codebook_weight=float(payload.get("codebook_weight", 0.0)),
            commitment_weight=float(payload.get("commitment_weight", 0.25)),
            usage_weight=float(payload.get("usage_weight", 0.0)),
            usage_temperature=float(payload.get("usage_temperature", 1.0)),
            use_zero_time_head=bool(payload.get("use_zero_time_head", False)),
        )


def get_tokenizer2_config(model_size: str = "base", **overrides: tp.Any) -> Tokenizer2Config:
    presets: dict[str, dict[str, int]] = {
        "tiny": {"d_model": 128, "ff_dim": 512, "n_layers": 2, "n_heads": 4, "latent_dim": 64},
        "small": {"d_model": 256, "ff_dim": 1024, "n_layers": 3, "n_heads": 4, "latent_dim": 128},
        "base": {"d_model": 384, "ff_dim": 1536, "n_layers": 3, "n_heads": 6, "latent_dim": 128},
        "large": {"d_model": 512, "ff_dim": 2048, "n_layers": 4, "n_heads": 8, "latent_dim": 128},
    }
    if model_size not in presets:
        raise ValueError(f"Unknown model_size={model_size!r}")
    payload: dict[str, tp.Any] = dict(presets[model_size])
    payload.update(overrides)
    return Tokenizer2Config(**payload)
