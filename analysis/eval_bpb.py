"""
Fixed-set validation BPB of a base checkpoint, one number per data source.

base_train reports the BPB on the validation split of its OWN training mixture, so a FineWeb-only model and a
math/code-mix model are scored on different text and their numbers cannot be compared. This script scores every
model on the same held-out documents of each source (the `val` split that prepare_data writes), in the same order.

    python -m analysis.eval_bpb --model-tag q1_fineweb_d8
    python -m analysis.eval_bpb --model-tag q1_mix_d8 --sources finemath,codeparrot --output results/q1_mix_d8.bpb.json

Sources without a built val split are skipped. Single GPU (or CPU); takes about a minute per model.
"""
import argparse
import json
import os

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_init, compute_cleanup, print0
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.dataset import list_parquet_files
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes


def main():
    parser = argparse.ArgumentParser(description="Fixed-set validation BPB per source of a base checkpoint")
    parser.add_argument("--model-tag", type=str, required=True, help="tag in base_checkpoints/")
    parser.add_argument("--step", type=int, default=None, help="checkpoint step (default: last)")
    parser.add_argument("--sources", type=str, default="fineweb,finemath,codeparrot")
    parser.add_argument("--eval-tokens", type=int, default=524288, help="tokens per source; keep it fixed across models")
    parser.add_argument("--device-batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, _, _, world_size, device = compute_init(device_type)
    assert world_size == 1, "run on one process"
    model, tokenizer, _ = load_model("base", device, phase="eval", model_tag=args.model_tag, step=args.step)
    model.eval()
    token_bytes = get_token_bytes(device=device)
    seq_len = model.config.sequence_len
    steps = max(1, args.eval_tokens // (args.device_batch_size * seq_len))

    result = {"model_tag": args.model_tag, "step": args.step, "eval_tokens": steps * args.device_batch_size * seq_len, "bpb": {}}
    for source in [s.strip() for s in args.sources.split(",") if s.strip()]:
        if not list_parquet_files(source, "val"):
            print0(f"{source:>12s}: no val split built, skipped")
            continue
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, args.device_batch_size, seq_len, split="val", mixture=[(source, 1.0)], device=device)
        bpb = evaluate_bpb(model, loader, steps, token_bytes)
        result["bpb"][source] = bpb
        print0(f"{source:>12s}: {bpb:.4f} bpb")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print0(f"Wrote {args.output}")
    compute_cleanup()


if __name__ == "__main__":
    main()
