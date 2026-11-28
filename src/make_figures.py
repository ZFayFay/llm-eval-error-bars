"""Draw every chart from results.json and checks/*.json. No number is typed by hand.

Usage: python src/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"

plt.rcParams.update({"font.size": 17, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.titlesize": 20, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 100})


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def style(ax):
    ax.grid(color="#eeeeee")
    ax.set_axisbelow(True)


def fig_coverage(res):
    pm = list(res["per_model"].values())
    x = [100 * v["drop_f1"] for v in pm]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.scatter(x, [100 * v["drop_coverage_naive"] for v in pm], s=80, color=ORANGE, edgecolor="white", lw=1, alpha=0.85, label="Naive error bars", zorder=3)
    ax.scatter(x, [100 * v["drop_coverage_clustered"] for v in pm], s=80, color=BLUE, edgecolor="white", lw=1, alpha=0.85, label="Clustered error bars", zorder=3)
    ax.axhline(95, color=INK, ls="--", lw=1.5)
    ax.text(max(x), 96.2, "promised: 95%", ha="right", color=INK, fontsize=15)
    ax.set_ylim(40, 100)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Model's score on the full DROP benchmark (F1)")
    ax.set_ylabel("Simulated evals where the 95% interval\ncontained the true score")
    ax.set_title("Naive error bars miss the true score far too often,\nand most for the best models")
    ax.legend(frameon=False, loc="lower left", fontsize=15)
    style(ax)
    fig.text(0.01, 0.01, f"Each dot is one of {len(pm)} models. {res['n_sims']:,} simulated evals of {res['passages_per_sim']} passages per model.", color=GREY, fontsize=14)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "01_coverage.png", dpi=160)
    plt.close(fig)


def fig_ratio(res):
    pm = list(res["per_model"].values())
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.scatter([100 * v["drop_f1"] for v in pm], [v["drop_se_ratio"] for v in pm], s=70, color=ORANGE, edgecolor="white", lw=1, label="All questions", zorder=3)
    ax.scatter([100 * v["drop_f1"] for v in pm], [v["drop_se_ratio_without_decimal"] for v in pm], s=70, color=BLUE, edgecolor="white", lw=1,
               label="Without decimal-answer questions (scoring bug)", zorder=3)
    ax.axhline(res["hypotheses"]["H3"]["paper_value"], color=INK, ls="--", lw=1.5)
    ax.text(2, res["hypotheses"]["H3"]["paper_value"] + 0.05, f"paper's value for DROP: {res['hypotheses']['H3']['paper_value']}", color=INK, fontsize=15)
    ax.axhline(1, color="#bbbbbb", lw=1)
    ax.set_ylim(0.6, 3.4)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Model's score on DROP (F1, all questions)")
    ax.set_ylabel("Clustered standard error divided by naive")
    ax.set_title("How much clustering widens the error bar depends\non the model, and on a scoring bug")
    ax.legend(frameon=False, loc="lower right", fontsize=15)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "02_se_ratio.png", dpi=160)
    plt.close(fig)


def fig_gsm(res):
    pm = list(res["per_model"].values())
    x = [100 * v["gsm8k_acc"] for v in pm]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.scatter(x, [100 * v["gsm8k_coverage_clt"] for v in pm], s=70, color=ORANGE, edgecolor="white", lw=1, label="CLT interval (mean ± 1.96 SE)", zorder=3)
    ax.scatter(x, [100 * v["gsm8k_coverage_wilson"] for v in pm], s=70, color=BLUE, edgecolor="white", lw=1, label="Wilson interval", zorder=3)
    ax.axhline(95, color=INK, ls="--", lw=1.5)
    ax.axhspan(94, 96, color="#dddddd", alpha=0.5, zorder=0)
    ax.text(30, 92.6, "promised: 95%\n(grey band: plus or minus 1 point)", ha="center", va="top", color=INK, fontsize=15)
    ax.set_ylim(84, 99)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Model's accuracy on the full GSM8K benchmark")
    ax.set_ylabel("Simulated evals where the 95% interval\ncontained the true accuracy")
    ax.set_title(f"With {res['gsm8k_questions_per_sim']} independent questions the plain interval\nworks, except for models that score near zero")
    ax.legend(frameon=False, loc="lower right", fontsize=15)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "03_gsm8k_clt.png", dpi=160)
    plt.close(fig)


def fig_pairs():
    rows = sorted(json.load(open(ROOT / "checks" / "pairs_drop.json")), key=lambda r: r["true_difference"])
    fig, ax = plt.subplots(figsize=(10, 6.4))
    x = [100 * r["true_difference"] for r in rows]
    ax.scatter(x, [100 * r["power_empirical_unpaired"] for r in rows], s=70, color=ORANGE, edgecolor="white", lw=1, label="Unpaired test (scores treated as independent)", zorder=3)
    ax.scatter(x, [100 * r["power_empirical_paired"] for r in rows], s=70, color=BLUE, edgecolor="white", lw=1, label="Paired test (question-by-question differences)", zorder=3)
    ax.axhline(5, color=INK, ls="--", lw=1.2)
    ax.text(12, 6.5, "5%: rate when there is no gap", ha="right", color=INK, fontsize=14)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("True score gap between two neighboring models (F1 points, log scale)")
    ax.set_ylabel("Simulated evals where the gap\nwas detected (p < 0.05)")
    ax.set_title("Comparing two models question by question\nfinds gaps the unpaired test misses")
    ax.legend(frameon=False, loc="upper left", fontsize=15)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "04_paired_power.png", dpi=160)
    plt.close(fig)


def fig_cover(res):
    h = res["hypotheses"]
    naive, clus = h["H1"]["naive_coverage"]["median"], h["H2"]["clustered_coverage"]["median"]
    fig = plt.figure(figsize=(16, 9), facecolor="#0e1a2b")
    ax = fig.add_axes([0.07, 0.17, 0.86, 0.48], facecolor="#0e1a2b")
    for y, r, c, name in [(1.1, naive, ORANGE, "Naive error bars"), (0, clus, "#338ced", "Clustered error bars")]:
        ax.barh(y, 100 * r, color=c, height=0.55)
        ax.text(100 * r - 1.5, y, pct(r), va="center", ha="right", color="white", fontsize=44, fontweight="bold")
        ax.text(0, y + 0.31, name, color="white", fontsize=24, va="bottom")
    ax.axvline(95, color="white", ls="--", lw=2)
    ax.text(95.6, 1.7, "promised:\n95%", color="white", fontsize=20, va="center")
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.6, 1.9)
    ax.axis("off")
    fig.text(0.07, 0.83, "Error bars on LLM benchmarks", color="white", fontsize=46, fontweight="bold")
    fig.text(0.07, 0.72, "How often the 95% interval contained the true score (median model)", color="#c9d6e6", fontsize=28)
    fig.text(0.07, 0.05, f"{res['data']['models']} open models, {res['n_sims']:,} simulated evals each, real per-question results on DROP.", color="#c9d6e6", fontsize=24)
    fig.savefig(FIG / "cover.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    res = json.load(open(ROOT / "results.json"))
    fig_coverage(res)
    fig_ratio(res)
    fig_gsm(res)
    fig_pairs()
    fig_cover(res)
    print("figures written:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
