"""
Q2 (Best data recipe): summary figure and formatted tables for Q2a (mix ratios),
Q2b (FineWeb heuristic filtering), and Q2c (multi-epoch repetition) at d8 @ 3e17 FLOPs.

Matches the visual style of analysis/q1_scaling.py so Q1 and Q2 figures look unified in the report.

    python -m analysis.q2_plots
"""
import argparse
import csv
import os

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# Yusen's Q1 FineWeb-only d8@3e17 reference run (same pipeline, budget, and SFT)
Q1_FINEWEB_D8 = {
    "tag": "q1_fineweb_d8",
    "mixture": "fineweb:1.0",
    "final_score": "3.27",
    "math": "2.95",
    "code": "3.60",
    "arithmetic": "2.50",
    "gsm8k_easy": "3.40",
    "python_math": "5.00",
    "mbpp_easy": "2.20",
    "bpb_fineweb": "1.0804",
    "bpb_finemath": "1.5170",
    "bpb_codeparrot": "1.6545",
}


def load_by_tag(path):
    rows = {"q1_fineweb_d8": Q1_FINEWEB_D8}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["tag"]] = r
    return rows


def make_figure(rows, out_png, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # --- Panel A: Q2a Mixture Ratios ---
    ax = axes[0]
    mix_order = [
        ("q1_fineweb_d8", "100/0/0"),
        ("q2_mix_40_35_25", "40/35/25"),
        ("q2_mix_10_70_20", "10/70/20"),
        ("q2_mix_0_50_50", "0/50/50"),
        ("q2_mix_10_30_60", "10/30/60"),
        ("q2_mix_5_65_30", "5/65/30"),
        ("q2_mix_10_60_30", "10/60/30"),
    ]
    labels = [lbl for _, lbl in mix_order]
    scores = [float(rows[tag]["final_score"]) for tag, _ in mix_order]
    bar_colors = [COLORS[1] if tag == "q2_mix_10_60_30" else COLORS[0] for tag, _ in mix_order]
    y = np.arange(len(labels))
    bars = ax.barh(y, scores, color=bar_colors, height=0.62, zorder=3)
    ax.axvline(8.87, color=TEXT2, ls="--", lw=1.1, zorder=1)
    ax.text(9.05, 0.25, "d12 base\n(8.87)", fontsize=7.5, color=TEXT2, va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    for bar, sc in zip(bars, scores):
        ax.text(sc + 0.16, bar.get_y() + bar.get_height() / 2, f"{sc:.2f}",
                va="center", ha="left", fontsize=8.5, color=TEXT,
                fontweight="bold" if sc > 10 else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=TEXT)
    ax.set_xlim(0, 12.0)
    ax.set_xlabel("validation score (%)", color=TEXT2, fontsize=9)
    ax.set_title("a) mixture ratio (web/math/code)", fontsize=10.5, color=TEXT, loc="left")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)

    # --- Panel B: Q2b FineWeb Filtering (2x2 ablation) ---
    ax = axes[1]
    groups = ["40% web\n(40/35/25)", "10% web\n(10/60/30)"]
    unfilt = [float(rows["q2_mix_40_35_25"]["final_score"]), float(rows["q2_mix_10_60_30"]["final_score"])]
    hq = [float(rows["q2b_hq_40_35_25"]["final_score"]), float(rows["q2b_hq_10_60_30"]["final_score"])]
    stem = [float(rows["q2b_stem_40_35_25"]["final_score"]), float(rows["q2b_stem_10_60_30"]["final_score"])]
    x = np.arange(len(groups))
    w = 0.25
    b1 = ax.bar(x - w, unfilt, width=w, color=COLORS[0], label="unfiltered", zorder=3)
    b2 = ax.bar(x, hq, width=w, color=COLORS[2], label="HQ filter (57%)", zorder=3)
    b3 = ax.bar(x + w, stem, width=w, color=COLORS[1], label="STEM filter (2.4%)", zorder=3)
    for bars_g in (b1, b2, b3):
        for b in bars_g:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.18, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.5, color=TEXT)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("validation score (%)", color=TEXT2, fontsize=9)
    ax.set_title("b) FineWeb heuristic filtering", fontsize=10.5, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)

    # --- Panel C: Q2c Data Repetition (Score + Domain Val BPB) ---
    ax = axes[2]
    rep_order = [
        ("q2_mix_10_60_30", "1x fresh"),
        ("q2c_rep_4ep_code", "4x code\nonly"),
        ("q2c_rep_4ep_both", "4x math\n+ code"),
        ("q2c_rep_16ep_both", "16x math\n+ code"),
    ]
    r_labels = [lbl for _, lbl in rep_order]
    r_scores = [float(rows[t]["final_score"]) for t, _ in rep_order]
    r_bpb_m = [float(rows[t]["bpb_finemath"]) for t, _ in rep_order]
    r_bpb_c = [float(rows[t]["bpb_codeparrot"]) for t, _ in rep_order]
    rx = np.arange(len(r_labels))

    l1 = ax.bar(rx, r_scores, width=0.48, color="#dce9f9", edgecolor=COLORS[0], lw=1.2, label="val score (%)", zorder=2)
    for b, sc in zip(l1, r_scores):
        ax.text(b.get_x() + b.get_width() / 2, sc + 0.2, f"{sc:.2f}",
                ha="center", va="bottom", fontsize=8, color=COLORS[0], fontweight="bold")
    ax.set_xticks(rx)
    ax.set_xticklabels(r_labels, fontsize=8, color=TEXT)
    ax.set_ylim(0, 13.8)
    ax.set_ylabel("validation score (%)", color=COLORS[0], fontsize=9)
    ax.tick_params(axis="y", colors=COLORS[0])
    ax.tick_params(axis="x", colors=TEXT)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)

    ax2 = ax.twinx()
    p1 = ax2.plot(rx, r_bpb_m, color=COLORS[1], lw=2.0, marker="o", ms=6.5, mec="white", mew=1.4, label="FineMath BPB", zorder=4)
    p2 = ax2.plot(rx, r_bpb_c, color=COLORS[2], lw=2.0, marker="s", ms=6.0, mec="white", mew=1.4, label="CodeParrot BPB", zorder=4)
    ax2.set_ylim(0.4, 2.95)
    ax2.set_ylabel("val BPB (lower is better)", color=TEXT2, fontsize=9)
    ax2.tick_params(axis="y", colors=TEXT2)
    for s in ax2.spines.values():
        s.set_visible(False)
    # Annotate key BPB cliff points
    ax2.annotate(f"{r_bpb_m[2]:.2f}", (rx[2], r_bpb_m[2]), xytext=(-12, 8), textcoords="offset points",
                 ha="center", fontsize=7.8, color=COLORS[1], fontweight="bold")
    ax2.annotate(f"{r_bpb_m[3]:.2f}", (rx[3], r_bpb_m[3]), xytext=(-10, 7), textcoords="offset points",
                 ha="center", fontsize=7.8, color=COLORS[1], fontweight="bold")
    ax2.annotate(f"{r_bpb_c[1]:.3f}", (rx[1], r_bpb_c[1]), xytext=(0, -13), textcoords="offset points",
                 ha="center", fontsize=7.8, color=COLORS[2])

    handles = [l1, p1[0], p2[0]]
    ax.legend(handles, ["val score (%)", "FineMath BPB", "CodeParrot BPB"],
              frameon=False, fontsize=7.8, loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax.set_title("c) multi-epoch repetition (10/60/30)", fontsize=10.5, color=TEXT, loc="left")

    fig.suptitle("Q2: pretraining data ablations at d8 and 3e17 FLOPs (fixed baseline SFT)",
                 x=0.01, ha="left", fontsize=11.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_png} and {out_pdf}")


def main():
    p = argparse.ArgumentParser(description="Generate Q2 summary plots from experiments/q2_results.csv")
    p.add_argument("--csv", default="experiments/q2_results.csv")
    p.add_argument("--png", default="results/q2_summary.png")
    p.add_argument("--pdf", default="results/q2_summary.pdf")
    a = p.parse_args()
    rows = load_by_tag(a.csv)
    make_figure(rows, a.png, a.pdf)


if __name__ == "__main__":
    main()
