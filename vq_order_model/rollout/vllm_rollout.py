from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import logging
import os
from pathlib import Path
import typing as tp

import numpy as np
import torch

if tp.TYPE_CHECKING:
    from vq_order_model.vq_tokenizer2.tokenizer import TickAwareTokenizerBundle
else:
    TickAwareTokenizerBundle = tp.Any

FEATURE_ORDER = (
    "relative_mid_price",
    "relative_open_price",
    "log_volume",
    "delta_time_seconds",
    "action",
    "side",
)


PromptIds = list[int]


@dataclass(frozen=True)
class VLLMOrderRolloutConfig:
    ar_model: str
    tokenizer_checkpoint: str
    codebook_size: int = 16384
    tokenizer_device: str = "cuda"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    dtype: str = "auto"
    trust_remote_code: bool = False
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    enforce_eager: bool = False
    seed: int | None = None

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 1024
    min_tokens: int = 0
    repetition_penalty: float = 1.0

    include_prompt: bool = False
    denormalize: bool = False
    decoder_batch_size: int = 64

    def __post_init__(self) -> None:
        if int(self.codebook_size) <= 1:
            raise ValueError("codebook_size must be greater than 1")
        if int(self.tensor_parallel_size) <= 0:
            raise ValueError("tensor_parallel_size must be positive")
        if not 0.0 < float(self.gpu_memory_utilization) <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if int(self.max_tokens) <= 0:
            raise ValueError("max_tokens must be positive")
        if int(self.min_tokens) < 0:
            raise ValueError("min_tokens must be non-negative")
        if float(self.temperature) < 0.0:
            raise ValueError("temperature must be non-negative")
        if not 0.0 < float(self.top_p) <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if int(self.decoder_batch_size) <= 0:
            raise ValueError("decoder_batch_size must be positive")

    @property
    def allowed_token_ids(self) -> list[int]:
        return list(range(int(self.codebook_size)))

    def to_dict(self) -> dict[str, tp.Any]:
        return {
            "ar_model": self.ar_model,
            "tokenizer_checkpoint": self.tokenizer_checkpoint,
            "codebook_size": int(self.codebook_size),
            "tokenizer_device": self.tokenizer_device,
            "tensor_parallel_size": int(self.tensor_parallel_size),
            "gpu_memory_utilization": float(self.gpu_memory_utilization),
            "dtype": self.dtype,
            "trust_remote_code": bool(self.trust_remote_code),
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "enforce_eager": bool(self.enforce_eager),
            "seed": self.seed,
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "max_tokens": int(self.max_tokens),
            "min_tokens": int(self.min_tokens),
            "repetition_penalty": float(self.repetition_penalty),
            "include_prompt": bool(self.include_prompt),
            "denormalize": bool(self.denormalize),
            "decoder_batch_size": int(self.decoder_batch_size),
        }


@dataclass
class DecodedRollout:
    prompt_ids: np.ndarray
    generated_ids: np.ndarray
    decoded_features: np.ndarray
    feature_order: tuple[str, ...]

    @property
    def all_ids(self) -> np.ndarray:
        if self.prompt_ids.size == 0:
            return self.generated_ids
        return np.concatenate([self.prompt_ids, self.generated_ids], axis=1)


def _import_vllm() -> tuple[tp.Any, tp.Any]:
    os.environ.setdefault("VLLM_USE_V1", "0")
    logging.getLogger("vllm.inputs.preprocess").setLevel(logging.ERROR)
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:  # pragma: no cover - depends on deployment env
        raise ImportError(
            "vLLM is required for VLLMOrderRollout. Install vllm in the inference environment."
        ) from exc
    logging.getLogger("vllm.inputs.preprocess").setLevel(logging.ERROR)
    return LLM, SamplingParams


def load_any_tokenizer(
    checkpoint: str | Path,
    *,
    map_location: str | torch.device,
    device: str | torch.device,
) -> TickAwareTokenizerBundle:
    resolved = Path(checkpoint).expanduser().resolve()
    payload = torch.load(resolved, map_location="cpu")
    model_config = payload.get("model_config", {}) if isinstance(payload, dict) else {}
    feature_order = tuple(str(item) for item in model_config.get("feature_order", FEATURE_ORDER))
    if str(model_config.get("format", "")) != "vq_order_tokenizer2_open_only" and len(feature_order) != 5:
        raise ValueError(
            "This release only includes vq_tokenizer2 checkpoints. "
            f"Unsupported tokenizer config format={model_config.get('format')!r}, feature_order={feature_order!r}."
        )
    try:
        from vq_order_model.vq_tokenizer2.tokenizer import load_tokenizer as load_tokenizer2
    except ImportError:  # pragma: no cover - direct script execution
        from vq_tokenizer2.tokenizer import load_tokenizer as load_tokenizer2  # type: ignore
    return load_tokenizer2(resolved, map_location=map_location, device=device)


def _prompt_payload(prompt_ids: PromptIds) -> dict[str, list[int]]:
    # vLLM accepts TokensPrompt-compatible dictionaries with prompt_token_ids.
    return {"prompt_token_ids": [int(item) for item in prompt_ids]}


def _extract_output_token_ids(request_output: tp.Any) -> list[int]:
    outputs = getattr(request_output, "outputs", None)
    if not outputs:
        return []
    first = outputs[0]
    token_ids = getattr(first, "token_ids", None)
    if token_ids is None:
        return []
    return [int(item) for item in token_ids]


class CodebookMaskLogitsProcessor:
    def __init__(self, codebook_size: int) -> None:
        self.codebook_size = int(codebook_size)

    def __call__(self, *args: tp.Any) -> tp.Any:
        logits = args[-1]
        logits[..., self.codebook_size :] = float("-inf")
        return logits


def _build_sampling_params(config: VLLMOrderRolloutConfig) -> tp.Any:
    _, SamplingParams = _import_vllm()
    kwargs: dict[str, tp.Any] = {
        "temperature": float(config.temperature),
        "top_p": float(config.top_p),
        "top_k": int(config.top_k),
        "max_tokens": int(config.max_tokens),
        "min_tokens": int(config.min_tokens),
        "repetition_penalty": float(config.repetition_penalty),
        "logits_processors": [CodebookMaskLogitsProcessor(config.codebook_size)],
        "detokenize": False,
        "ignore_eos": True,
        "skip_special_tokens": False,
    }
    return SamplingParams(**kwargs)


def _build_llm(config: VLLMOrderRolloutConfig) -> tp.Any:
    LLM, _ = _import_vllm()
    kwargs: dict[str, tp.Any] = {
        "model": config.ar_model,
        "tensor_parallel_size": int(config.tensor_parallel_size),
        "gpu_memory_utilization": float(config.gpu_memory_utilization),
        "dtype": config.dtype,
        "trust_remote_code": bool(config.trust_remote_code),
        "enforce_eager": bool(config.enforce_eager),
        "skip_tokenizer_init": True,
    }
    if config.max_model_len is not None:
        kwargs["max_model_len"] = int(config.max_model_len)
    if config.max_num_seqs is not None:
        kwargs["max_num_seqs"] = int(config.max_num_seqs)
    if config.max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = int(config.max_num_batched_tokens)
    if config.seed is not None:
        kwargs["seed"] = int(config.seed)
    return LLM(**kwargs)


def _as_prompt_list(prompt_ids: np.ndarray | tp.Sequence[tp.Sequence[int]] | tp.Sequence[int]) -> list[PromptIds]:
    try:
        array = np.asarray(prompt_ids, dtype=np.int64)
    except ValueError:
        rows = tp.cast(tp.Sequence[tp.Sequence[int]], prompt_ids)
        return [[int(item) for item in row if int(item) >= 0] for row in rows]
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"prompt_ids must be 1D or 2D, got shape {array.shape}")
    return [[int(item) for item in row.tolist() if int(item) >= 0] for row in array]


def _validate_code_ids(values: np.ndarray, *, codebook_size: int, name: str) -> None:
    if values.size == 0:
        return
    min_id = int(values.min())
    max_id = int(values.max())
    if min_id < 0 or max_id >= int(codebook_size):
        raise ValueError(
            f"{name} ids must be in [0, {codebook_size}), got min={min_id}, max={max_id}"
        )


class VLLMOrderRollout:
    def __init__(
        self,
        config: VLLMOrderRolloutConfig,
        *,
        llm: tp.Any | None = None,
        tokenizer: TickAwareTokenizerBundle | None = None,
    ) -> None:
        self.config = config
        self.llm = llm if llm is not None else _build_llm(config)
        self.sampling_params = _build_sampling_params(config)
        self.tokenizer = tokenizer

    def _get_tokenizer(self) -> TickAwareTokenizerBundle:
        if self.tokenizer is None:
            self.tokenizer = load_any_tokenizer(
                self.config.tokenizer_checkpoint,
                map_location="cpu",
                device=self.config.tokenizer_device,
            )
        return self.tokenizer

    def release_llm(self) -> None:
        if self.llm is None:
            return
        self.llm = None
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except RuntimeError:
                pass
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def generate_ids(
        self,
        prompt_ids: np.ndarray | tp.Sequence[tp.Sequence[int]] | tp.Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        prompts = _as_prompt_list(prompt_ids)
        if not prompts:
            raise ValueError("prompt_ids must contain at least one prompt")
        if any(len(prompt) == 0 for prompt in prompts):
            raise ValueError("Every prompt must contain at least one non-padding token id")
        prompt_array = pad_token_id_array(prompts, pad_value=-1)
        flat_prompt_values = np.concatenate(
            [np.asarray(prompt, dtype=np.int64) for prompt in prompts],
            axis=0,
        )
        _validate_code_ids(flat_prompt_values, codebook_size=self.config.codebook_size, name="prompt")

        if self.llm is None:
            raise RuntimeError("vLLM engine has been released; create a new rollout object to generate again")

        outputs = self.llm.generate(
            [_prompt_payload(prompt) for prompt in prompts],
            self.sampling_params,
            use_tqdm=False,
        )
        generated = [_extract_output_token_ids(item) for item in outputs]
        generated_array = pad_token_id_array(generated, pad_value=-1)
        valid_generated = generated_array[generated_array >= 0]
        _validate_code_ids(valid_generated, codebook_size=self.config.codebook_size, name="generated")

        return prompt_array, generated_array

    def decode_ids(self, code_ids: np.ndarray) -> np.ndarray:
        if code_ids.ndim != 2:
            raise ValueError(f"code_ids must have shape [batch, seq], got {code_ids.shape}")
        if np.any(code_ids < 0):
            raise ValueError("decode_ids expects dense code ids without padding")
        _validate_code_ids(code_ids, codebook_size=self.config.codebook_size, name="decode")
        decoded = self._get_tokenizer().decode(
            code_ids,
            denormalize=bool(self.config.denormalize),
            device=self.config.tokenizer_device,
        )
        return decoded["features"].astype(np.float32, copy=False)

    def rollout(
        self,
        prompt_ids: np.ndarray | tp.Sequence[tp.Sequence[int]] | tp.Sequence[int],
    ) -> list[DecodedRollout]:
        prompt_array, generated_array = self.generate_ids(prompt_ids)
        self.release_llm()
        prompts: list[np.ndarray] = []
        generated_rows: list[np.ndarray] = []
        decode_targets: list[np.ndarray] = []
        for batch_idx in range(generated_array.shape[0]):
            generated = generated_array[batch_idx]
            generated = generated[generated >= 0].astype(np.int64, copy=False)
            prompt = prompt_array[batch_idx]
            prompt = prompt[prompt >= 0].astype(np.int64, copy=False)
            decode_target = (
                np.concatenate([prompt, generated], axis=0)
                if self.config.include_prompt
                else generated
            )
            prompts.append(prompt)
            generated_rows.append(generated)
            decode_targets.append(decode_target.astype(np.int64, copy=False))

        feature_order = tuple(str(item) for item in self._get_tokenizer().config.feature_order)
        decoded_features: list[np.ndarray] = [
            np.empty((0, len(feature_order)), dtype=np.float32) for _ in decode_targets
        ]
        decoder_batch_size = int(self.config.decoder_batch_size)
        non_empty = [idx for idx, target in enumerate(decode_targets) if target.size > 0]
        for start in range(0, len(non_empty), decoder_batch_size):
            chunk_indices = non_empty[start : start + decoder_batch_size]
            max_len = max(int(decode_targets[idx].size) for idx in chunk_indices)
            dense = np.zeros((len(chunk_indices), max_len), dtype=np.int64)
            for local_idx, item_idx in enumerate(chunk_indices):
                target = decode_targets[item_idx]
                dense[local_idx, : target.size] = target
            chunk_features = self.decode_ids(dense)
            for local_idx, item_idx in enumerate(chunk_indices):
                decoded_features[item_idx] = chunk_features[local_idx, : decode_targets[item_idx].size]

        results: list[DecodedRollout] = []
        for prompt, generated, features in zip(prompts, generated_rows, decoded_features, strict=True):
            results.append(
                DecodedRollout(
                    prompt_ids=prompt[None, :],
                    generated_ids=generated[None, :],
                    decoded_features=features[None, :, :],
                    feature_order=feature_order,
                )
            )
        return results


def pad_token_id_array(rows: tp.Sequence[tp.Sequence[int]], *, pad_value: int) -> np.ndarray:
    max_len = max((len(row) for row in rows), default=0)
    output = np.full((len(rows), max_len), int(pad_value), dtype=np.int64)
    for index, row in enumerate(rows):
        if row:
            output[index, : len(row)] = np.asarray(row, dtype=np.int64)
    return output


def load_prompt_ids(path: str | Path, *, max_prompts: int | None = None) -> np.ndarray:
    resolved = Path(path).expanduser().resolve()
    if resolved.suffix == ".npy":
        array = np.load(resolved)
    elif resolved.suffix == ".npz":
        payload = np.load(resolved)
        if "prompt_ids" in payload:
            array = payload["prompt_ids"]
        elif "codes" in payload:
            array = payload["codes"]
        else:
            raise KeyError(f"{resolved} must contain prompt_ids or codes")
    elif resolved.suffix in {".json", ".jsonl"}:
        rows: list[list[int]] = []
        with open(resolved, "r", encoding="utf-8") as handle:
            if resolved.suffix == ".jsonl":
                for line in handle:
                    if line.strip():
                        payload = json.loads(line)
                        rows.append([int(item) for item in payload["prompt_ids"]])
            else:
                payload = json.load(handle)
                key = "prompt_ids" if "prompt_ids" in payload else "codes"
                rows = [[int(item) for item in row] for row in payload[key]]
        array = pad_token_id_array(rows, pad_value=-1)
    else:
        raise ValueError(f"Unsupported prompt id file suffix: {resolved.suffix}")
    array = np.asarray(array, dtype=np.int64)
    if array.ndim == 1:
        array = array[None, :]
    if max_prompts is not None:
        array = array[: int(max_prompts)]
    return array


def save_decoded_rollout_npz(path: str | Path, rollouts: tp.Sequence[DecodedRollout]) -> None:
    if not rollouts:
        raise ValueError("rollouts must be non-empty")
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    prompt_ids = pad_token_id_array(
        [item.prompt_ids.reshape(-1).tolist() for item in rollouts],
        pad_value=-1,
    )
    generated_ids = pad_token_id_array(
        [item.generated_ids.reshape(-1).tolist() for item in rollouts],
        pad_value=-1,
    )
    max_features = max(item.decoded_features.shape[1] for item in rollouts)
    feature_order = tuple(str(item) for item in rollouts[0].feature_order)
    features = np.full(
        (len(rollouts), max_features, len(feature_order)),
        np.nan,
        dtype=np.float32,
    )
    for index, item in enumerate(rollouts):
        length = item.decoded_features.shape[1]
        features[index, :length, :] = item.decoded_features[0]
    np.savez(
        resolved,
        prompt_ids=prompt_ids,
        generated_ids=generated_ids,
        decoded_features=features,
        feature_order=np.asarray(feature_order, dtype=np.str_),
    )
