from __future__ import annotations

from dataclasses import dataclass
import time
import typing as tp
from pathlib import Path

import numpy as np
import torch
from torch import nn

try:
    from vq_order_model.ar_model_w_lob.config import OrderARConfig
    from vq_order_model.ar_model_w_lob.model import build_order_ar_model_with_lob, validate_input_ids
    from vq_order_model.rollout.vllm_rollout import (
        DecodedRollout,
        load_any_tokenizer,
        pad_token_id_array,
        save_decoded_rollout_npz,
    )
except ImportError:  # pragma: no cover - direct script execution
    from ar_model_w_lob.config import OrderARConfig  # type: ignore
    from ar_model_w_lob.model import build_order_ar_model_with_lob, validate_input_ids  # type: ignore
    from rollout.vllm_rollout import (  # type: ignore
        DecodedRollout,
        load_any_tokenizer,
        pad_token_id_array,
        save_decoded_rollout_npz,
    )


PromptIds = list[int]


@dataclass(frozen=True)
class LobConditioning:
    lob: np.ndarray
    initial_state_float: np.ndarray

    def __post_init__(self) -> None:
        lob = np.asarray(self.lob)
        state = np.asarray(self.initial_state_float)
        if lob.ndim == 3:
            lob = lob[None, ...]
            object.__setattr__(self, "lob", lob)
        if state.ndim == 1:
            state = state[None, ...]
            object.__setattr__(self, "initial_state_float", state)
        if lob.ndim != 4 or tuple(lob.shape[1:]) != (2, 10, 2):
            raise ValueError(f"lob must have shape [B, 2, 10, 2], got {lob.shape}")
        if state.ndim != 2:
            raise ValueError(f"initial_state_float must have shape [B, n_state], got {state.shape}")
        if int(lob.shape[0]) != int(state.shape[0]):
            raise ValueError(f"lob batch {lob.shape[0]} != initial_state_float batch {state.shape[0]}")


@dataclass(frozen=True)
class CachedLobRolloutConfig:
    checkpoint: str
    tokenizer_checkpoint: str | None = None
    codebook_size: int | None = None
    device: str = "cuda"
    dtype: str = "bf16"
    tokenizer_device: str = "cuda"
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None
    include_prompt: bool = False
    denormalize: bool = False
    decoder_batch_size: int = 64
    generation_batch_size: int | None = None
    seed: int | None = None
    compile_decode: bool = False
    prepend_bos_for_model: bool = False

    def __post_init__(self) -> None:
        if int(self.max_tokens) <= 0:
            raise ValueError("max_tokens must be positive")
        if float(self.temperature) < 0.0:
            raise ValueError("temperature must be non-negative")
        if not 0.0 < float(self.top_p) <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k is not None and int(self.top_k) <= 0:
            raise ValueError("top_k must be positive when provided")
        if int(self.decoder_batch_size) <= 0:
            raise ValueError("decoder_batch_size must be positive")
        if self.generation_batch_size is not None and int(self.generation_batch_size) <= 0:
            raise ValueError("generation_batch_size must be positive when provided")

    def to_dict(self) -> dict[str, tp.Any]:
        return {
            "checkpoint": self.checkpoint,
            "tokenizer_checkpoint": self.tokenizer_checkpoint,
            "codebook_size": self.codebook_size,
            "device": self.device,
            "dtype": self.dtype,
            "tokenizer_device": self.tokenizer_device,
            "max_tokens": int(self.max_tokens),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": self.top_k,
            "include_prompt": bool(self.include_prompt),
            "denormalize": bool(self.denormalize),
            "decoder_batch_size": int(self.decoder_batch_size),
            "generation_batch_size": self.generation_batch_size,
            "seed": self.seed,
            "compile_decode": bool(self.compile_decode),
            "prepend_bos_for_model": bool(self.prepend_bos_for_model),
        }


def _load_torch_checkpoint(path: str | Path) -> dict[str, tp.Any]:
    resolved = Path(path).expanduser().resolve()
    try:
        return torch.load(resolved, map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover - older torch compatibility
        return torch.load(resolved, map_location="cpu")


def _torch_dtype(name: str, device: torch.device) -> torch.dtype | None:
    normalized = str(name).lower()
    if normalized in {"auto", "none", "fp32", "float32"}:
        return None
    if normalized in {"bf16", "bfloat16"}:
        if device.type != "cuda":
            return None
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        if device.type != "cuda":
            return None
        return torch.float16
    raise ValueError(f"Unsupported dtype: {name}")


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


def _validate_token_ids(values: np.ndarray, *, vocab_size: int, name: str) -> None:
    if values.size == 0:
        return
    min_id = int(values.min())
    max_id = int(values.max())
    if min_id < 0 or max_id >= int(vocab_size):
        raise ValueError(
            f"{name} ids must be in [0, {vocab_size}), got min={min_id}, max={max_id}"
        )


def load_lob_conditioning(path: str | Path, *, max_items: int | None = None) -> LobConditioning:
    resolved = Path(path).expanduser().resolve()
    if resolved.suffix == ".npy":
        lob = np.load(resolved)
        raise ValueError(
            f"{resolved} only contains LOB values. Use .npz with keys lob and initial_state_float."
        )
    if resolved.suffix != ".npz":
        raise ValueError(f"Unsupported conditioning file suffix: {resolved.suffix}")
    payload = np.load(resolved)
    try:
        if "lob" in payload:
            lob = payload["lob"]
        elif "initial_lob" in payload:
            lob = payload["initial_lob"]
        else:
            raise KeyError(f"{resolved} must contain key lob or initial_lob")
        if "initial_state_float" in payload:
            state = payload["initial_state_float"]
        elif "state_float" in payload:
            state = payload["state_float"]
        elif "float" in payload:
            state = payload["float"]
        else:
            raise KeyError(f"{resolved} must contain key initial_state_float, state_float, or float")
        if max_items is not None:
            lob = lob[: int(max_items)]
            state = state[: int(max_items)]
        return LobConditioning(
            lob=np.asarray(lob, dtype=np.float32),
            initial_state_float=np.asarray(state, dtype=np.float32),
        )
    finally:
        payload.close()


def load_lob_conditioning_pair(
    *,
    lob_path: str | Path,
    initial_state_path: str | Path,
    max_items: int | None = None,
) -> LobConditioning:
    resolved_lob = Path(lob_path).expanduser().resolve()
    resolved_state = Path(initial_state_path).expanduser().resolve()
    lob = np.load(resolved_lob)
    if resolved_state.suffix != ".npz":
        raise ValueError(f"initial_state_path must be .npz, got {resolved_state}")
    payload = np.load(resolved_state)
    try:
        if "float" in payload:
            state = payload["float"]
        elif "initial_state_float" in payload:
            state = payload["initial_state_float"]
        elif "state_float" in payload:
            state = payload["state_float"]
        else:
            raise KeyError(f"{resolved_state} must contain key float, initial_state_float, or state_float")
        if max_items is not None:
            lob = lob[: int(max_items)]
            state = state[: int(max_items)]
        return LobConditioning(
            lob=np.asarray(lob, dtype=np.float32),
            initial_state_float=np.asarray(state, dtype=np.float32),
        )
    finally:
        payload.close()


def load_lob_conditioning_from_prompt_meta(
    path: str | Path,
    *,
    start_row: int = 0,
    end_row: int | None = None,
    max_items: int | None = None,
) -> LobConditioning:
    resolved = Path(path).expanduser().resolve()
    with np.load(resolved, allow_pickle=False) as payload:
        lob_paths = np.asarray(payload["initial_lob_path"]).astype(str)
        state_paths = np.asarray(payload["initial_state_path"]).astype(str)
        window_indices = np.asarray(payload["window_index"], dtype=np.int64)
    total = int(window_indices.shape[0])
    start = max(0, int(start_row))
    stop = total if end_row is None else min(total, int(end_row))
    if max_items is not None:
        stop = min(stop, start + max(0, int(max_items)))
    if start >= stop:
        raise ValueError(f"empty prompt meta slice: start={start}, end={stop}, total={total}")

    lob_rows: list[np.ndarray] = []
    state_rows: list[np.ndarray] = []
    lob_cache: dict[str, np.ndarray] = {}
    state_cache: dict[str, np.ndarray] = {}
    for row in range(start, stop):
        lob_path = str(lob_paths[row])
        state_path = str(state_paths[row])
        window_idx = int(window_indices[row])
        lob_array = lob_cache.get(lob_path)
        if lob_array is None:
            lob_array = np.load(Path(lob_path).expanduser().resolve(), mmap_mode="r")
            lob_cache[lob_path] = lob_array
        state_array = state_cache.get(state_path)
        if state_array is None:
            npz = np.load(Path(state_path).expanduser().resolve())
            try:
                state_array = np.asarray(npz["float"], dtype=np.float32)
            finally:
                npz.close()
            state_cache[state_path] = state_array
        lob_rows.append(np.asarray(lob_array[window_idx], dtype=np.float32))
        state_rows.append(np.asarray(state_array[window_idx], dtype=np.float32))
    return LobConditioning(
        lob=np.stack(lob_rows, axis=0).astype(np.float32, copy=False),
        initial_state_float=np.stack(state_rows, axis=0).astype(np.float32, copy=False),
    )


def _expand_conditioning(conditioning: LobConditioning, batch_size: int) -> LobConditioning:
    if int(conditioning.lob.shape[0]) == int(batch_size):
        return conditioning
    if int(conditioning.lob.shape[0]) != 1:
        raise ValueError(
            f"conditioning batch {conditioning.lob.shape[0]} must equal prompt batch {batch_size}, "
            "or be 1 for broadcasting"
        )
    return LobConditioning(
        lob=np.repeat(conditioning.lob, int(batch_size), axis=0),
        initial_state_float=np.repeat(conditioning.initial_state_float, int(batch_size), axis=0),
    )


class TorchCachedLobRollout:
    def __init__(
        self,
        config: CachedLobRolloutConfig,
        *,
        model: nn.Module | None = None,
        tokenizer: tp.Any | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() or not config.device.startswith("cuda") else "cpu")
        self.autocast_dtype = _torch_dtype(config.dtype, self.device)
        if config.seed is not None:
            torch.manual_seed(int(config.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(config.seed))
        self.model = model if model is not None else self._load_model(config.checkpoint)
        self.model.eval()
        self.tokenizer = tokenizer
        if bool(config.compile_decode):
            self._decode_one = torch.compile(self._decode_one, mode="reduce-overhead")  # type: ignore[method-assign]

    @property
    def ar_config(self) -> OrderARConfig:
        return tp.cast(tp.Any, self.model).config

    @property
    def codebook_size(self) -> int:
        return int(self.config.codebook_size or self.ar_config.codebook_size)

    def _load_model(self, checkpoint: str | Path) -> nn.Module:
        payload = _load_torch_checkpoint(checkpoint)
        if "ar_config" not in payload or "model_state_dict" not in payload:
            raise KeyError(f"{checkpoint} must be an ar_model_w_lob torch checkpoint with ar_config/model_state_dict")
        ar_config = OrderARConfig.from_dict(payload["ar_config"])
        if not bool(ar_config.use_lob_prefix):
            raise ValueError("checkpoint config has use_lob_prefix=False; use vq_order_model.rollout for order-only models")
        model = build_order_ar_model_with_lob(ar_config)
        model.load_state_dict(payload["model_state_dict"])
        if self.autocast_dtype is None:
            model.to(self.device)
        else:
            model.to(device=self.device, dtype=self.autocast_dtype)
        return model

    def _get_tokenizer(self) -> tp.Any:
        if self.config.tokenizer_checkpoint is None:
            raise ValueError("tokenizer_checkpoint is required for decoded rollout output")
        if self.tokenizer is None:
            self.tokenizer = load_any_tokenizer(
                self.config.tokenizer_checkpoint,
                map_location="cpu",
                device=self.config.tokenizer_device,
            )
        return self.tokenizer

    def _sample_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits[:, : self.codebook_size] # B,T,vocab
        temperature = float(self.config.temperature)
        if temperature == 0.0:
            return torch.argmax(logits, dim=-1)
        logits = logits / max(temperature, 1e-6)
        top_k = self.config.top_k
        if top_k is not None:
            values, _ = torch.topk(logits, k=min(int(top_k), logits.shape[-1]), dim=-1) # B,T,vocab --> B,T,top_k
            logits = logits.masked_fill(logits < values[:, -1:].to(logits.dtype), float("-inf")) # (B, T, 1) 第topk大的值，小于的都填充-inf
        if float(self.config.top_p) < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            remove = cumulative > float(self.config.top_p)
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    def _make_attention_mask(self, batch_size: int, seq_len: int) -> torch.Tensor:
        return torch.ones((int(batch_size), int(seq_len)), dtype=torch.long, device=self.device)

    def _model_prompt_from_codes(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        if not bool(self.config.prepend_bos_for_model):
            return prompt_ids
        bos_token_id = self.ar_config.bos_token_id
        if bos_token_id is None:
            raise ValueError("prepend_bos_for_model=True but ar_config.bos_token_id is None")
        if prompt_ids.shape[1] > 0 and bool((prompt_ids[:, 0] == int(bos_token_id)).all().item()):
            return prompt_ids
        bos = torch.full(
            (prompt_ids.shape[0], 1),
            int(bos_token_id),
            dtype=prompt_ids.dtype,
            device=prompt_ids.device,
        )
        return torch.cat([bos, prompt_ids], dim=1)

    def prefill(
        self,
        *,
        prompt_ids: torch.Tensor,
        lob: torch.Tensor,
        initial_state_float: torch.Tensor,
    ) -> tuple[torch.Tensor, tp.Any, torch.Tensor]:
        validate_input_ids(prompt_ids, vocab_size=int(self.ar_config.vocab_size))
        model_any = tp.cast(tp.Any, self.model)
        order_embeds = model_any.llama.get_input_embeddings()(prompt_ids)
        prefix_embeds = model_any.lob_encoder(lob, initial_state_float).to(dtype=order_embeds.dtype)
        inputs_embeds = torch.cat([prefix_embeds, order_embeds], dim=1)
        attention_mask = self._make_attention_mask(prompt_ids.shape[0], inputs_embeds.shape[1])
        outputs = model_any.llama(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
            logits_to_keep=1,
        )
        return outputs.logits[:, -1, :], outputs.past_key_values, attention_mask

    def _decode_one(
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values: tp.Any,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, tp.Any]:
        model_any = tp.cast(tp.Any, self.model)
        outputs = model_any.llama(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        return outputs.logits[:, -1, :], outputs.past_key_values

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids: np.ndarray | tp.Sequence[tp.Sequence[int]] | tp.Sequence[int],
        conditioning: LobConditioning,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        prompts = _as_prompt_list(prompt_ids)
        if not prompts:
            raise ValueError("prompt_ids must contain at least one prompt")
        if any(len(prompt) == 0 for prompt in prompts):
            raise ValueError("Every prompt must contain at least one non-padding token id")
        prompt_array = pad_token_id_array(prompts, pad_value=-1)
        conditioning = _expand_conditioning(conditioning, len(prompts))
        flat_prompt_values = np.concatenate(
            [np.asarray(prompt, dtype=np.int64) for prompt in prompts],
            axis=0,
        )
        _validate_token_ids(flat_prompt_values, vocab_size=int(self.ar_config.vocab_size), name="prompt")

        generated_rows: list[list[int]] = []
        total_prefill_tokens = 0
        total_decode_tokens = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()

        for prompt_index, prompt in enumerate(prompts):
            prompt_tensor = torch.tensor(prompt, dtype=torch.long, device=self.device).unsqueeze(0)
            model_prompt_tensor = self._model_prompt_from_codes(prompt_tensor)
            lob_tensor = torch.as_tensor(
                conditioning.lob[prompt_index : prompt_index + 1],
                dtype=torch.float32,
                device=self.device,
            )
            state_tensor = torch.as_tensor(
                conditioning.initial_state_float[prompt_index : prompt_index + 1],
                dtype=torch.float32,
                device=self.device,
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=self.autocast_dtype is not None,
            ):
                logits, past_key_values, attention_mask = self.prefill(
                    prompt_ids=model_prompt_tensor,
                    lob=lob_tensor,
                    initial_state_float=state_tensor,
                )
            total_prefill_tokens += int(model_prompt_tensor.shape[1]) + int(self.ar_config.lob_prefix_tokens)
            next_token = self._sample_logits(logits)
            generated: list[int] = []
            for token_index in range(int(self.config.max_tokens)):
                generated.append(int(next_token.item()))
                total_decode_tokens += 1
                if token_index == int(self.config.max_tokens) - 1:
                    break
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones((1, 1), dtype=attention_mask.dtype, device=attention_mask.device),
                    ],
                    dim=1,
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=self.autocast_dtype is not None,
                ):
                    logits, past_key_values = self._decode_one(
                        input_ids=next_token.view(1, 1),
                        past_key_values=past_key_values,
                        attention_mask=attention_mask,
                    )
                next_token = self._sample_logits(logits)
            generated_rows.append(generated)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        generated_array = pad_token_id_array(generated_rows, pad_value=-1)
        valid_generated = generated_array[generated_array >= 0]
        _validate_code_ids(valid_generated, codebook_size=self.codebook_size, name="generated")
        metrics = {
            "elapsed_seconds": float(elapsed),
            "prefill_tokens": float(total_prefill_tokens),
            "generated_tokens": float(total_decode_tokens),
            "generated_tokens_per_second": float(total_decode_tokens / max(elapsed, 1e-9)),
        }
        return prompt_array, generated_array, metrics

    @torch.inference_mode()
    def _generate_ids_batched_once(
        self,
        prompt_array: np.ndarray,
        conditioning: LobConditioning,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        flat_prompt_values = np.asarray(prompt_array[prompt_array >= 0], dtype=np.int64)
        _validate_token_ids(flat_prompt_values, vocab_size=int(self.ar_config.vocab_size), name="prompt")

        batch_size = int(prompt_array.shape[0])
        prompt_tensor = torch.as_tensor(prompt_array, dtype=torch.long, device=self.device)
        model_prompt_tensor = self._model_prompt_from_codes(prompt_tensor)
        lob_tensor = torch.as_tensor(conditioning.lob, dtype=torch.float32, device=self.device)
        state_tensor = torch.as_tensor(conditioning.initial_state_float, dtype=torch.float32, device=self.device)
        generated = torch.empty((batch_size, int(self.config.max_tokens)), dtype=torch.long, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_dtype is not None,
        ):
            logits, past_key_values, attention_mask = self.prefill(
                prompt_ids=model_prompt_tensor,
                lob=lob_tensor,
                initial_state_float=state_tensor,
            )
        next_token = self._sample_logits(logits)
        for token_index in range(int(self.config.max_tokens)):
            generated[:, token_index] = next_token
            if token_index == int(self.config.max_tokens) - 1:
                break
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones((batch_size, 1), dtype=attention_mask.dtype, device=attention_mask.device),
                ],
                dim=1,
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=self.autocast_dtype is not None,
            ):
                logits, past_key_values = self._decode_one(
                    input_ids=next_token[:, None],
                    past_key_values=past_key_values,
                    attention_mask=attention_mask,
                )
            next_token = self._sample_logits(logits)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        generated_array = generated.cpu().numpy().astype(np.int64, copy=False)
        _validate_code_ids(generated_array, codebook_size=self.codebook_size, name="generated")
        total_prefill_tokens = batch_size * (int(model_prompt_tensor.shape[1]) + int(self.ar_config.lob_prefix_tokens))
        total_decode_tokens = batch_size * int(self.config.max_tokens)
        metrics = {
            "elapsed_seconds": float(elapsed),
            "prefill_tokens": float(total_prefill_tokens),
            "generated_tokens": float(total_decode_tokens),
            "generated_tokens_per_second": float(total_decode_tokens / max(elapsed, 1e-9)),
        }
        return prompt_array, generated_array, metrics

    @torch.inference_mode()
    def generate_ids_batched(
        self,
        prompt_ids: np.ndarray | tp.Sequence[tp.Sequence[int]] | tp.Sequence[int],
        conditioning: LobConditioning,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        prompts = _as_prompt_list(prompt_ids)
        if not prompts:
            raise ValueError("prompt_ids must contain at least one prompt")
        lengths = {len(prompt) for prompt in prompts}
        if len(lengths) != 1:
            return self.generate_ids(prompt_ids, conditioning)
        if 0 in lengths:
            raise ValueError("Every prompt must contain at least one non-padding token id")
        prompt_array = pad_token_id_array(prompts, pad_value=-1)
        conditioning = _expand_conditioning(conditioning, len(prompts))
        generation_batch_size = self.config.generation_batch_size
        if generation_batch_size is None or int(prompt_array.shape[0]) <= int(generation_batch_size):
            return self._generate_ids_batched_once(prompt_array, conditioning)

        prompt_parts: list[np.ndarray] = []
        generated_parts: list[np.ndarray] = []
        elapsed = 0.0
        prefill_tokens = 0.0
        generated_tokens = 0.0
        batch_size = int(generation_batch_size)
        for start in range(0, int(prompt_array.shape[0]), batch_size):
            stop = min(int(prompt_array.shape[0]), start + batch_size)
            sub_conditioning = LobConditioning(
                lob=conditioning.lob[start:stop],
                initial_state_float=conditioning.initial_state_float[start:stop],
            )
            sub_prompt, sub_generated, sub_metrics = self._generate_ids_batched_once(
                prompt_array[start:stop],
                sub_conditioning,
            )
            prompt_parts.append(sub_prompt)
            generated_parts.append(sub_generated)
            elapsed += float(sub_metrics["elapsed_seconds"])
            prefill_tokens += float(sub_metrics["prefill_tokens"])
            generated_tokens += float(sub_metrics["generated_tokens"])
        metrics = {
            "elapsed_seconds": float(elapsed),
            "prefill_tokens": float(prefill_tokens),
            "generated_tokens": float(generated_tokens),
            "generated_tokens_per_second": float(generated_tokens / max(elapsed, 1e-9)),
        }
        return np.concatenate(prompt_parts, axis=0), np.concatenate(generated_parts, axis=0), metrics

    def decode_ids(self, code_ids: np.ndarray) -> np.ndarray:
        if code_ids.ndim != 2:
            raise ValueError(f"code_ids must have shape [batch, seq], got {code_ids.shape}")
        if np.any(code_ids < 0):
            raise ValueError("decode_ids expects dense code ids without padding")
        _validate_code_ids(code_ids, codebook_size=self.codebook_size, name="decode")
        decoded = self._get_tokenizer().decode(
            code_ids,
            denormalize=bool(self.config.denormalize),
            device=self.config.tokenizer_device,
        )
        return decoded["features"].astype(np.float32, copy=False)

    def rollout(
        self,
        prompt_ids: np.ndarray | tp.Sequence[tp.Sequence[int]] | tp.Sequence[int],
        conditioning: LobConditioning,
        *,
        batched: bool = True,
    ) -> tuple[list[DecodedRollout], dict[str, float]]:
        if batched:
            prompt_array, generated_array, metrics = self.generate_ids_batched(prompt_ids, conditioning)
        else:
            prompt_array, generated_array, metrics = self.generate_ids(prompt_ids, conditioning)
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
        return results, metrics


__all__ = [
    "CachedLobRolloutConfig",
    "DecodedRollout",
    "LobConditioning",
    "TorchCachedLobRollout",
    "load_lob_conditioning",
    "load_lob_conditioning_pair",
    "load_lob_conditioning_from_prompt_meta",
    "save_decoded_rollout_npz",
]
