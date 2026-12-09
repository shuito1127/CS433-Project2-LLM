"""
Q1 (data vs. size) at a fixed proxy budget: fixed-set val BPB against model size, one curve per pretraining mixture.

Reads the Q1 rows of experiments/results.csv, recovers each run's scaling params and pretraining tokens from its
depth (same model builder as plan_budget), fits BPB as a parabola in log(params) per mixture and source, and reports
the compute-optimal size N* and its tokens/param. It also extrapolates N* to a larger budget by keeping that
tokens/param fixed (Chinchilla-style N* ~ C^0.5; with one proxy budget the exponent is assumed, not measured).

    python -m analysis.q1_scaling                               # table + fit, writes results/q1_scaling.png
    python -m analysis.q1_scaling --target-flops 2.7e18         # also suggest a depth for that pretraining budget
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np

from scripts.plan_budget import build_model, scaling_params

SOURCES = ["fineweb", "finemath", "codeparrot"]
COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#f2a600"}  # categorical slots in fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(path):
    runs = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["question"] != "Q1" or not r["depth"]:
                continue
            model = build_model({"depth": int(r["depth"])})
            n = scaling_params(model)
            tokens = float(r["pretrain_flops"]) / model.estimate_flops()
            runs.append({**r, "depth": int(r["depth"]), "params": n, "tokens": tokens, "tpp": tokens / n})
    # a rerun of the same tag replaces the earlier row (the CSV itself stays append-only)
    latest = {r["tag"]: r for r in runs}
    return sorted(latest.values(), key=lambda r: (r["mixture"], r["depth"]))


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


def plot(by_mix, fits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axes = plt.subplots(1, len(SOURCES), figsize=(12, 3.8), sharex=True)
    for ax, src in zip(axes, SOURCES):
        for i, (mix, runs) in enumerate(by_mix.items()):
            pts = [(r["params"] / 1e6, float(r[f"bpb_{src}"])) for r in runs if r[f"bpb_{src}"]]
            if not pts:
                continue
            xs, ys = zip(*pts)
            color = COLORS[i % len(COLORS)]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=mix, zorder=3)
            for r, x, y in zip(runs, xs, ys):
                ax.annotate(f"d{r['depth']}", (x, y), textcoords="offset points", xytext=(0, 9),
                            ha="center", fontsize=8, color=TEXT2)
            fit = fits.get((mix, src))
            if fit:
                ax.axvline(fit[0] / 1e6, color=color, lw=1, ls=":", zorder=1, label=f"fitted optimum ({mix})")
        ax.set_xscale("log")
        ax.set_xticks([20, 30, 50, 70, 100])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(x=0.08, y=0.15)
        ax.set_title(f"val BPB on {src}", fontsize=11, color=TEXT, loc="left")
        ax.set_xlabel("scaling params (M)", color=TEXT2)
        ax.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("bits per byte (lower is better)", color=TEXT2)
    axes[0].legend(frameon=False, fontsize=9, title="pretraining mixture", title_fontsize=9)
    fig.suptitle("Q1: model size vs. fixed-set val BPB at a fixed 3e17 FLOPs", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--csv", default="experiments/results.csv")
    p.add_argument("--plot", default="results/q1_scaling.png")
    p.add_argument("--proxy-flops", type=float, default=3e17)
    p.add_argument("--target-flops", type=float, default=None, help="pretraining FLOPs of the final run")
    a = p.parse_args()

    runs = load_runs(a.csv)
    by_mix = defaultdict(list)
    for r in runs:
        by_mix[r["mixture"]].append(r)

    print(f"{'mixture':<34s} {'depth':>5s} {'params':>8s} {'tokens':>8s} {'tok/param':>9s} {'score':>6s} "
          + " ".join(f"{'bpb_' + s:>14s}" for s in SOURCES))
    for mix, rs in by_mix.items():
        for r in rs:
            print(f"{mix:<34s} {r['depth']:5d} {r['params'] / 1e6:7.1f}M {r['tokens'] / 1e9:7.2f}B {r['tpp']:9.1f} "
                  f"{r['final_score']:>6s} " + " ".join(f"{r['bpb_' + s] or '-':>14s}" for s in SOURCES))

    fits = {}
    print("\nCompute-optimal size at the proxy budget (parabola in log N):")
    for mix, rs in by_mix.items():
        for src in SOURCES:
            pts = [(r["params"], float(r[f"bpb_{src}"]), r["tokens"]) for r in rs if r[f"bpb_{src}"]]
            fit = fit_optimum([q[0] for q in pts], [q[1] for q in pts]) if pts else None
            if fit is None:
                print(f"  {mix:<34s} {src:<11s} no interior minimum")
                continue
            fits[(mix, src)] = fit
            n_star = fit[0]
            tokens_star = np.exp(np.interp(np.log(n_star), np.log([q[0] for q in pts]), np.log([q[2] for q in pts])))
            line = (f"  {mix:<34s} {src:<11s} N* = {n_star / 1e6:6.1f}M  BPB* = {fit[1]:.4f}  "
                    f"tokens/param* = {tokens_star / n_star:5.1f}")
            if a.target_flops:
                n_big = n_star * math.sqrt(a.target_flops / a.proxy_flops)
                d, n_d = depth_for_params(n_big)
                line += f"  -> at {a.target_flops:.2g}: N* ~ {n_big / 1e6:.0f}M, nearest d{d} ({n_d / 1e6:.0f}M)"
            print(line)
    plot(by_mix, fits, a.plot)


if __name__ == "__main__":
    main()
