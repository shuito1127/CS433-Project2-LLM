"""
Error analysis of the per-problem outputs that scripts.evaluate saves (--save-outputs results/<tag>.outputs.jsonl).

Every item of the validation suite (data/val) gets exactly one category, checked in this order:

    math   correct | repetitive (degenerate loop) | no_marker (no '####' final answer)
           | copied (the answer is a number from the question) | wrong_value
    code   correct | no_code | syntax_error (incl. cut-off programs) | missing_function (entry point not defined)
           | fails_tests (well-formed program, wrong or crashing on the hidden tests)

Only static checks: the model's programs are never executed here (correctness comes from the evaluation itself).

    python -m analysis.q1_errors                                   # all results/*.outputs.jsonl
    python -m analysis.q1_errors --examples q1_fineweb_1e18_d12    # also print examples per category
"""
import argparse
import ast
import csv
import glob
import json
import os
import re
from collections import Counter

from tasks.eval_suite import NUMBER_RE, extract_program, load_suite, parse_number

CATEGORIES = {
    "math": ["correct", "repetitive", "no_marker", "copied", "wrong_value"],
    "code": ["correct", "no_code", "syntax_error", "missing_function", "fails_tests"],
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots, fixed order
TEXT, TEXT2 = "#191919", "#666666"


def is_repetitive(text, min_repeats=3):
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 5]
    return bool(lines) and Counter(lines).most_common(1)[0][1] >= min_repeats


def classify(item, out):
    text = out["output"] or ""
    if str(out["correct"]) == "True":
        return "correct"
    if item["family"] == "math":
        if is_repetitive(text):
            return "repetitive"
        if "####" not in text:
            return "no_marker"
        pred = parse_number(out.get("extracted"))
        question_numbers = {parse_number(n) for n in NUMBER_RE.findall(item["question"])}
        if pred is not None and pred in question_numbers:
            return "copied"
        return "wrong_value"
    code = extract_program(text)
    if not code.strip():
        return "no_code"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if item["entry_point"] not in defined:
        return "missing_function"
    return "fails_tests"


def run_meta(tag):
    with open(f"results/{tag}.json", encoding="utf-8") as f:
        ev = json.load(f)
    depth = int(re.search(r"_d(\d+)$", tag).group(1))
    budget = float(f"{ev['budget']['total_flops']:.0e}")
    mix = "mix" if "_mix" in tag else "web"
    label = f"{mix} d{depth} @ {budget:.0e}".replace("e+", "e") + (" (batch 512)" if "b512" in tag else "")
    return {"tag": tag, "depth": depth, "budget": budget, "mix": mix, "label": label}


def analyse(tag, items):
    rows = [json.loads(l) for l in open(f"results/{tag}.outputs.jsonl", encoding="utf-8")]
    cats = {fam: Counter() for fam in CATEGORIES}
    by_cat = {}
    for out in rows:
        item = items[out["id"]]
        c = classify(item, out)
        cats[item["family"]][c] += 1
        by_cat.setdefault((item["family"], c), []).append((item, out))
    lengths = [len(o["output"] or "") for o in rows]
    return cats, by_cat, sum(lengths) / len(lengths)


def plot(metas, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(metas) + 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, fam in zip(axes, CATEGORIES):
        for y, m in enumerate(metas):
            counts = results[m["tag"]][0][fam]
            total, left = sum(counts.values()), 0.0
            for i, c in enumerate(CATEGORIES[fam]):
                w = 100 * counts[c] / total
                ax.barh(y, w, left=left, color=COLORS[i], edgecolor="white", linewidth=2, height=0.7,
                        label=c if y == 0 else None)
                if w >= 7:
                    ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=8, color="white")
                left += w
        ax.set_title(f"{fam} items", loc="left", fontsize=11, color=TEXT)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of items", color=TEXT2)
        ax.tick_params(colors=TEXT2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
    axes[0].set_yticks(range(len(metas)), [m["label"] for m in metas])
    axes[0].invert_yaxis()
    fig.suptitle("Q1 error analysis: failure types per run (validation suite; web = FineWeb only, mix = 10/60/30)",
                 x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--suite", default="data/val")
    p.add_argument("--pattern", default="results/q1_*.outputs.jsonl")
    p.add_argument("--csv", default="results/q1_errors.csv")
    p.add_argument("--plot", default="results/q1_errors.png")
    p.add_argument("--examples", default=None, help="tag to print examples of each category for")
    p.add_argument("--n-examples", type=int, default=2)
    a = p.parse_args()

    items = {it["id"]: it for it in load_suite(a.suite)}
    tags = [os.path.basename(f)[: -len(".outputs.jsonl")] for f in glob.glob(a.pattern)]
    metas = sorted((run_meta(t) for t in tags), key=lambda m: (m["mix"] != "web", m["budget"], "b512" in m["tag"], m["depth"]))
    results = {m["tag"]: analyse(m["tag"], items) for m in metas}

    fields = ["tag", "depth", "budget", "avg_output_chars"] + [f"{fam}_{c}" for fam in CATEGORIES for c in CATEGORIES[fam]]
    print(f"{'run':<24s} {'chars':>6s}  " + "  ".join(
        f"{fam}: " + " ".join(f"{c[:8]:>8s}" for c in CATEGORIES[fam]) for fam in CATEGORIES))
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in metas:
            cats, _, avg_len = results[m["tag"]]
            row = {"tag": m["tag"], "depth": m["depth"], "budget": f"{m['budget']:.0e}", "avg_output_chars": f"{avg_len:.0f}"}
            pct = {}
            for fam in CATEGORIES:
                total = sum(cats[fam].values())
                for c in CATEGORIES[fam]:
                    pct[(fam, c)] = 100 * cats[fam][c] / total
                    row[f"{fam}_{c}"] = f"{pct[(fam, c)]:.1f}"
            w.writerow(row)
            print(f"{m['label']:<24s} {avg_len:6.0f}  " + "  ".join(
                f"{fam}: " + " ".join(f"{pct[(fam, c)]:7.1f}%" for c in CATEGORIES[fam]) for fam in CATEGORIES))
    print(f"Wrote {a.csv}")

    if a.examples:
        _, by_cat, _ = results[a.examples]
        for (fam, c), pairs in sorted(by_cat.items()):
            if c == "correct":
                continue
            print(f"\n===== {a.examples} | {fam} / {c} ({len(pairs)} items)")
            for item, out in pairs[: a.n_examples]:
                ref = item.get("answer") or item.get("entry_point")
                print(f"--- {item['id']} | ref: {ref} | extracted: {str(out.get('extracted'))[:60]!r}")
                print(f"Q: {item['question'][:200]}")
                print(f"A: {(out['output'] or '')[:400]}")
    plot(metas, results, a.plot)


if __name__ == "__main__":
    main()
