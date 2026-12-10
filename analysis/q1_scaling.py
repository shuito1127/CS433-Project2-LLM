"""
Q1 (data vs. size): fixed-set val BPB against model size, one curve per (pretraining mixture, compute budget).

Reads the Q1 rows of experiments/results.csv, recovers each run's scaling params and pretraining tokens from its
depth (same model builder as plan_budget), fits BPB as a parabola in log(params) per curve and source, and reports
the compute-optimal size N* and its tokens/param. With two or more budgets for a mixture it measures the exponent
a in N* ~ C^a; otherwise it assumes the Chinchilla a = 0.5. Rows whose notes say "ablation" (e.g. a batch-size
override) are kept out of the curves and compared with the matching baseline run instead.

    python -m analysis.q1_scaling                               # tables + fits, writes results/q1_scaling.png
    python -m analysis.q1_scaling --target-flops 2.9e18         # also suggest a depth for that pretraining budget
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np

from scripts.plan_budget import build_model, scaling_params

SOURCES = ["fineweb", "finemath", "codeparrot"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # categorical slots, fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CHINCHILLA_A = 0.5


def load_runs(path, extra=()):
    """Q1 rows of `path`, plus rows picked by tag from other CSVs (extra = ["file.csv:tag", ...]), e.g. a Q2 run
    made with the same pipeline that doubles as a point on a Q1 curve."""
    rows = []
    with open(path, encoding="utf-8") as f:
        rows += [r for r in csv.DictReader(f) if r["question"] == "Q1"]
    for spec in extra:
        file, tag = spec.rsplit(":", 1)
        with open(file, encoding="utf-8") as f:
            picked = [r for r in csv.DictReader(f) if r["tag"] == tag]
        if not picked:
            raise SystemExit(f"tag {tag} not found in {file}")
        rows += picked
    runs = []
    for r in rows:
        if not r["depth"]:
            continue
        model = build_model({"depth": int(r["depth"])})
        n = scaling_params(model)
        tokens = float(r["pretrain_flops"]) / model.estimate_flops()
        budget = float(f"{float(r['total_flops']):.0e}")  # 2.998e17 -> 3e17
        runs.append({**r, "depth": int(r["depth"]), "params": n, "tokens": tokens, "tpp": tokens / n,
                     "budget": budget, "ablation": "ablation" in (r.get("notes") or "")})
    latest = {r["tag"]: r for r in runs}  # a rerun of the same tag replaces the earlier row (the CSV stays append-only)
    return sorted(latest.values(), key=lambda r: (r["mixture"], r["budget"], r["depth"]))


def fit_optimum(params, bpb):
    """Parabola in log N; returns (N*, BPB*) or None if there is no interior minimum."""
    if len(params) < 3:
        return None
    x = np.log(params)
    a, b, c = np.polyfit(x, bpb, 2)
    if a <= 0:
        return None
    x_star = -b / (2 * a)
    if not (x.min() <= x_star <= x.max()):
        return None
    return math.exp(x_star), a * x_star ** 2 + b * x_star + c


def depth_for_params(target):
    best = min(range(4, 33, 2), key=lambda d: abs(math.log(scaling_params(build_model({"depth": d})) / target)))
    return best, scaling_params(build_model({"depth": best}))


def short_mix(mix):
    """fineweb:1.0 -> FineWeb; fineweb:0.1,finemath:0.6,codeparrot:0.3 -> web/math/code 10/60/30."""
    w = dict(part.split(":") for part in mix.split(","))
    if set(w) == {"fineweb"}:
        return "FineWeb"
    if set(w) <= set(SOURCES):
        return "web/math/code " + "/".join(f"{float(w.get(s, 0)) * 100:.0f}" for s in SOURCES)
    return mix


def curve_name(mix, budget):
    return f"{short_mix(mix)} @ {budget:.0e}".replace("e+", "e")


def plot(curves, fits, path, relative=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axes = plt.subplots(1, len(SOURCES), figsize=(12, 3.9), sharex=True)
    for ax, src in zip(axes, SOURCES):
        depths = {}  # x -> depth, labelled once per panel along the top edge
        for i, (key, runs) in enumerate(curves.items()):
            pts = [(r["params"] / 1e6, float(r[f"bpb_{src}"]), r["depth"]) for r in runs if r[f"bpb_{src}"]]
            if not pts:
                continue
            xs, ys, ds = zip(*pts)
            if relative:  # excess over the curve's best run, so curves at very different levels share one axis
                ys = [y - min(ys) for y in ys]
            color = COLORS[i % len(COLORS)]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=curve_name(*key), zorder=3)
            depths.update(zip(xs, ds))
            fit = fits.get((key, src))
            if fit:
                ax.axvline(fit[0] / 1e6, color=color, lw=1, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xticks([20, 30, 50, 70, 100, 150, 200])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(x=0.08, y=0.22)
        for x, d in depths.items():
            ax.text(x, 0.97, f"d{d}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=TEXT2)
        ax.set_title(f"val BPB on {src}", fontsize=11, color=TEXT, loc="left")
        ax.set_xlabel("scaling params (M)", color=TEXT2)
        ax.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("BPB minus the curve's best" if relative else "bits per byte (lower is better)", color=TEXT2)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = min(len(labels), 4)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=9,
               title="pretraining mixture @ total FLOPs (dotted line: fitted optimum)", title_fontsize=9)
    fig.suptitle("Q1: model size vs. fixed-set val BPB at fixed compute", x=0.01, ha="left", fontsize=12, color=TEXT)
    rows = -(-len(labels) // ncol)
    fig.tight_layout(rect=(0, 0.08 + 0.05 * rows, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Wrote {path}")


def row_line(r):
    return (f"{r['mixture']:<26s} {r['budget']:7.0e} {r['depth']:5d} {r['params'] / 1e6:7.1f}M {r['tokens'] / 1e9:6.2f}B "
            f"{r['tpp']:9.1f} {r['final_score']:>6s} " + " ".join(f"{r['bpb_' + s] or '-':>9s}" for s in SOURCES))


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--csv", default="experiments/results.csv")
    p.add_argument("--plot", default="results/q1_scaling.png")
    p.add_argument("--target-flops", type=float, default=None, help="pretraining FLOPs of the final run")
    p.add_argument("--extra", nargs="*", default=[], metavar="CSV:TAG",
                   help="add rows by tag from another CSV, e.g. experiments/q2_results.csv:q2_mix_10_60_30")
    p.add_argument("--absolute", action="store_true", help="plot raw BPB instead of BPB minus each curve's best")
    a = p.parse_args()

    runs = load_runs(a.csv, a.extra)
    curves = defaultdict(list)
    for r in runs:
        if not r["ablation"]:
            curves[(r["mixture"], r["budget"])].append(r)

    header = (f"{'mixture':<26s} {'FLOPs':>7s} {'depth':>5s} {'params':>8s} {'tokens':>7s} {'tok/param':>9s} {'score':>6s} "
              + " ".join(f"{s[:9]:>9s}" for s in SOURCES))
    print(header)
    for rs in curves.values():
        for r in rs:
            print(row_line(r))

    fits = {}
    print("\nCompute-optimal size per curve (parabola in log N):")
    for key, rs in curves.items():
        for src in SOURCES:
            pts = [(r["params"], float(r[f"bpb_{src}"]), r["tokens"]) for r in rs if r[f"bpb_{src}"]]
            fit = fit_optimum([q[0] for q in pts], [q[1] for q in pts]) if pts else None
            if fit is None:
                print(f"  {curve_name(*key):<30s} {src:<11s} no interior minimum (need >= 3 points around the optimum)")
                continue
            fits[(key, src)] = fit
            tokens_star = math.exp(np.interp(math.log(fit[0]), np.log([q[0] for q in pts]), np.log([q[2] for q in pts])))
            print(f"  {curve_name(*key):<30s} {src:<11s} N* = {fit[0] / 1e6:6.1f}M  BPB* = {fit[1]:.4f}  "
                  f"tokens/param* = {tokens_star / fit[0]:5.1f}")

    print("\nScaling of N* with compute (N* ~ C^a):")
    for mix in sorted({k[0] for k in curves}):
        for src in SOURCES:
            pts = sorted((k[1], f[0]) for (k, s), f in fits.items() if k[0] == mix and s == src)
            if len(pts) >= 2:
                c, n = np.log([q[0] for q in pts]), np.log([q[1] for q in pts])
                exp_a, how = float(np.polyfit(c, n, 1)[0]), f"measured over {len(pts)} budgets"
            elif pts:
                exp_a, how = CHINCHILLA_A, "assumed (one budget)"
            else:
                continue
            line = f"  {mix:<26s} {src:<11s} a = {exp_a:.2f} ({how})"
            if a.target_flops:
                c_ref, n_ref = pts[-1]
                n_big = n_ref * (a.target_flops / c_ref) ** exp_a
                d, n_d = depth_for_params(n_big)
                line += f"  -> at {a.target_flops:.2g}: N* ~ {n_big / 1e6:.0f}M, nearest d{d} ({n_d / 1e6:.0f}M)"
            print(line)

    ablations = [r for r in runs if r["ablation"]]
    if ablations:
        print("\nAblations vs. the matching baseline run (same mixture, budget, depth):")
        for r in ablations:
            base = next((b for b in curves.get((r["mixture"], r["budget"]), []) if b["depth"] == r["depth"]), None)
            diffs = ""
            if base:
                diffs = "  dBPB " + " ".join(
                    f"{s}={float(r['bpb_' + s]) - float(base['bpb_' + s]):+.4f}" for s in SOURCES if r["bpb_" + s] and base["bpb_" + s])
                diffs += f"  dscore={float(r['final_score']) - float(base['final_score']):+.2f}"
            print(f"  {r['tag']:<26s} ({r['notes']}){diffs}")

    plot(curves, fits, a.plot, relative=not a.absolute)


if __name__ == "__main__":
    main()
