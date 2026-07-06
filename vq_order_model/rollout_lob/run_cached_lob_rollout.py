#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from vq_order_model.rollout.vllm_rollout import load_prompt_ids, save_decoded_rollout_npz
    from .cached_lob_rollout import (
        CachedLobRolloutConfig,
        TorchCachedLobRollout,
        load_lob_conditioning,
        load_lob_conditioning_from_prompt_meta,
        load_lob_conditioning_pair,
    )
except ImportError:  # pragma: no cover - direct script execution
    from rollout.vllm_rollout import load_prompt_ids, save_decoded_rollout_npz  # type: ignore
    from cached_lob_rollout import (  # type: ignore
        CachedLobRolloutConfig,
        TorchCachedLobRollout,
        load_lob_conditioning,
        load_lob_conditioning_from_prompt_meta,
        load_lob_conditioning_pair,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run KV-cache PyTorch rollout for LOB-prefix order AR models.")
    parser.add_argument("--checkpoint", required=True, help="ar_model_w_lob torch checkpoint, e.g. .../best.pt.")
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--prompt-ids", required=True, help=".npy/.npz/.json/.jsonl prompt code ids.")
    conditioning = parser.add_mutually_exclusive_group(required=True)
    conditioning.add_argument(
        "--conditioning",
        default=None,
        help=".npz with keys lob or initial_lob, and initial_state_float/state_float/float.",
    )
    conditioning.add_argument("--lob-path", default=None, help="initial_lob .npy sidecar.")
    conditioning.add_argument(
        "--prompt-meta-npz",
        default=None,
        help="downstream prepare_prompts .npz; loads LOB/state by initial_lob_path, initial_state_path, and window_index.",
    )
    parser.add_argument("--initial-state-path", default=None, help="initial_state .npz sidecar, required with --lob-path.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--codebook-size", type=int, default=None)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--end-row", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["auto", "none", "fp32", "float32", "bf16", "bfloat16", "fp16", "float16"])
    parser.add_argument("--tokenizer-device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--include-prompt", action="store_true")
    parser.add_argument(
        "--prepend-bos-for-model",
        action="store_true",
        help="Prepend BOS only inside the LOB AR model. Saved prompt_ids remain unchanged.",
    )
    parser.add_argument("--denormalize", action="store_true")
    parser.add_argument("--decoder-batch-size", type=int, default=64)
    parser.add_argument("--generation-batch-size", type=int, default=None)
    parser.add_argument("--no-batched", action="store_true", help="Generate each prompt separately instead of one equal-length batch.")
    parser.add_argument("--compile-decode", action="store_true")
    parser.add_argument("--print-config", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = CachedLobRolloutConfig(
        checkpoint=args.checkpoint,
        tokenizer_checkpoint=args.tokenizer_checkpoint,
        codebook_size=args.codebook_size,
        device=args.device,
        dtype=args.dtype,
        tokenizer_device=args.tokenizer_device,
        max_tokens=int(args.max_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        top_k=args.top_k,
        include_prompt=bool(args.include_prompt),
        denormalize=bool(args.denormalize),
        decoder_batch_size=int(args.decoder_batch_size),
        generation_batch_size=args.generation_batch_size,
        seed=args.seed,
        compile_decode=bool(args.compile_decode),
        prepend_bos_for_model=bool(args.prepend_bos_for_model),
    )
    if args.print_config:
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), flush=True)
    prompt_ids = load_prompt_ids(args.prompt_ids, max_prompts=None)
    start_row = int(args.start_row)
    end_row = prompt_ids.shape[0] if args.end_row is None else int(args.end_row)
    if start_row < 0 or end_row < start_row or end_row > prompt_ids.shape[0]:
        raise ValueError(f"invalid row range [{start_row}, {end_row}) for prompt rows={prompt_ids.shape[0]}")
    if args.max_prompts is not None:
        end_row = min(end_row, start_row + int(args.max_prompts))
    prompt_ids = prompt_ids[start_row:end_row]
    if args.lob_path is not None:
        if args.initial_state_path is None:
            raise ValueError("--initial-state-path is required when using --lob-path")
        conditioning = load_lob_conditioning_pair(
            lob_path=args.lob_path,
            initial_state_path=args.initial_state_path,
            max_items=args.max_prompts,
        )
    elif args.prompt_meta_npz is not None:
        conditioning = load_lob_conditioning_from_prompt_meta(
            args.prompt_meta_npz,
            start_row=start_row,
            end_row=end_row,
        )
    else:
        conditioning = load_lob_conditioning(args.conditioning, max_items=args.max_prompts)
    engine = TorchCachedLobRollout(config)
    rollouts, metrics = engine.rollout(prompt_ids, conditioning, batched=not bool(args.no_batched))
    save_decoded_rollout_npz(args.output, rollouts)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved decoded LOB rollouts to {Path(args.output).expanduser().resolve()}", flush=True)


if __name__ == "__main__":
    main()
