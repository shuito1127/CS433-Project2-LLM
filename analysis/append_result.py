"""
Append one run to the shared results table (experiments/results.csv): append-only, one row per run.

    python -m analysis.append_result --tag q1_fineweb_d8 --question Q1 --mixture fineweb:1.0 --depth 8 \
        --eval results/q1_fineweb_d8.json --bpb results/q1_fineweb_d8.bpb.json

Accuracies are in percent (like the evaluation printout); BPB per source is empty if not measured.
"""
import argparse
import csv
import json
import os
from datetime import datetime

COLUMNS = ["date", "question", "tag", "mixture", "depth", "total_flops", "pretrain_flops", "sft_flops",
           "final_score", "math", "code", "arithmetic", "gsm8k_easy", "python_math", "mbpp_easy",
           "bpb_fineweb", "bpb_finemath", "bpb_codeparrot", "notes"]


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--question", default="")
    p.add_argument("--mixture", default="")
    p.add_argument("--depth", default="")
    p.add_argument("--eval", required=True, help="results json of scripts.evaluate --output")
    p.add_argument("--bpb", default=None, help="json of analysis.eval_bpb --output")
    p.add_argument("--csv", default="experiments/results.csv")
    p.add_argument("--notes", default="")
    a = p.parse_args()

    with open(a.eval, encoding="utf-8") as f:
        ev = json.load(f)
    s, b = ev["summary"], ev["budget"]
    subset = {name.split("/", 1)[1]: v["accuracy"] for name, v in s["subsets"].items()}
    bpb = {}
    if a.bpb and os.path.exists(a.bpb):
        with open(a.bpb, encoding="utf-8") as f:
            bpb = json.load(f)["bpb"]
    pct = lambda x: "" if x is None else f"{100 * x:.2f}"
    row = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "question": a.question, "tag": a.tag,
        "mixture": a.mixture, "depth": a.depth,
        "total_flops": f"{b['total_flops']:.3e}", "pretrain_flops": f"{b['pretrain_flops']:.3e}", "sft_flops": f"{b['sft_flops']:.3e}",
        "final_score": pct(s["final_score"]), "math": pct(s["families"].get("math")), "code": pct(s["families"].get("code")),
        **{k: pct(subset.get(k)) for k in ("arithmetic", "gsm8k_easy", "python_math", "mbpp_easy")},
        **{f"bpb_{k}": (f"{bpb[k]:.4f}" if k in bpb else "") for k in ("fineweb", "finemath", "codeparrot")},
        "notes": a.notes,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"Appended {a.tag} to {a.csv}: score {row['final_score']}, BPB {bpb}")


if __name__ == "__main__":
    main()
