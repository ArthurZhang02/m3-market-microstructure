"""Run the requested generate-k / match-oldest-k rolling procedure."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .book import BookState
from .rolling import RollingInference
from .schema import Order, price_text, time_text, validate_k


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ar", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    validate_k(args.k)
    if args.rounds <= 0:
        parser.error("rounds must be positive")
    if args.output.exists():
        parser.error("Output directory already exists")
    pack = json.loads(args.input.read_text(encoding="utf-8"))
    if pack.get("format") != "m3_inference_input_v1":
        raise ValueError("Unsupported input pack format")
    if "k" in pack and int(pack["k"]) != args.k:
        raise ValueError("Input pack k differs from --k; prepare a context with the requested length")
    pending = [Order.from_dict(value) for value in pack["orders"]]
    book = BookState.from_pack(pack, pending)
    from .model import M3Model
    model = M3Model(args.ar, args.tokenizer, device=args.device, dtype=args.dtype,
                    temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed)
    rollout = RollingInference(model, book, pending, k=args.k)
    args.output.mkdir(parents=True)
    total_generated = total_matched = rounds = 0
    stop_reason = "round_budget"
    with (args.output / "generated_orders.csv").open("w", newline="", encoding="utf-8") as gen_file, \
         (args.output / "matched_orders.csv").open("w", newline="", encoding="utf-8") as matched_file, \
         (args.output / "fills.csv").open("w", newline="", encoding="utf-8") as fills_file, \
         (args.output / "rounds.jsonl").open("w", encoding="utf-8") as round_file:
        generated_writer, matched_writer = csv.writer(gen_file), csv.writer(matched_file)
        for writer in (generated_writer, matched_writer):
            writer.writerow(("round", "time", "action", "side", "price", "volume", "delta_time_seconds", "source"))
        fill_writer = csv.writer(fills_file)
        fill_writer.writerow(("round", "time", "phase", "price", "volume", "aggressor_side"))
        for _ in range(args.rounds):
            result = rollout.step()
            for orders, initial_seconds, writer in ((result.generated, result.generation_start_seconds, generated_writer),
                                                     (result.matched, result.start_seconds, matched_writer)):
                seconds = initial_seconds
                for order in orders:
                    seconds += order.delta_time_seconds
                    writer.writerow((result.index, time_text(seconds), order.action, order.side,
                                     price_text(order.price_int), order.volume, order.delta_time_seconds, order.source))
            for fill in book.fills:
                fill_writer.writerow((result.index, fill.time, fill.phase, price_text(fill.price),
                                      fill.volume, fill.aggressor_side))
            book.fills.clear()
            total_generated += len(result.generated)
            total_matched += len(result.matched)
            rounds = result.index
            record = {"round": rounds, "generated": len(result.generated), "matched": len(result.matched),
                      "pending": len(result.pending), "clock_seconds": result.end_seconds,
                      "stop_reason": result.stop_reason}
            round_file.write(json.dumps(record) + "\n")
            round_file.flush()
            print(json.dumps(record), flush=True)
            if result.stop_reason:
                stop_reason = result.stop_reason
                break
    book.engine.check_invariants()
    final_pack = book.to_pack(rollout.pending)
    final_pack["k"] = args.k
    final_pack["terminal"] = rollout.stopped
    (args.output / "final_state.json").write_text(json.dumps(final_pack, indent=2, allow_nan=False), encoding="utf-8")
    summary = {"k": args.k, "rounds": rounds, "generated": total_generated, "matched": total_matched,
               "pending": len(rollout.pending), "stop_reason": stop_reason,
               "ar": args.ar.name, "tokenizer": args.tokenizer.name,
               "matching_stats": dict(book.engine.stats)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
