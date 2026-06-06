#!/usr/bin/env python3
"""Generate the Intel Arrow Lake-U port summary charts for the README.

Data is transcribed from findings.md (the canonical narrative of the
Intel-Linux port) so the charts are reproducible without the raw
phase8_logs/ JSON. Section references point at the source rows.

    python3 benchmarks/gen_intel_charts.py

Outputs PNGs into benchmarks/charts/intel_*.png.
Requires: matplotlib (pip3 install matplotlib).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(HERE, "charts")
os.makedirs(CHARTS, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
    }
)

ACCENT = "#2563eb"   # hypura blue
MUTED = "#94a3b8"    # stock / reference grey
WARN = "#dc2626"     # cliff / regression red
GOOD = "#16a34a"     # green


def _save(fig, name):
    path = os.path.join(CHARTS, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))


def chart_throughput():
    """Per-model decode throughput on Arrow Lake-U. findings.md §13.3 table
    (lines 821-823) + README Intel table."""
    models = [
        "Granite 3.0\n1B A400M",
        "OLMoE-1B-7B\n(b=16)",
        "Gemma 3 1B",
        "Gemma 3 4B",
        "Gemma 4 26B-A4B\n(b=16)",
        "Mixtral 8x7B Q3\n(b=16)",
    ]
    tok_s = [101.6, 39.6, 35.8, 14.3, 9.86, 3.58]
    err = [0, 2.3, 0, 0, 0, 0.05]
    modes = [
        "FullResident",
        "SparseMoeMmap",
        "FullResident",
        "FullResident",
        "SparseMoeMmap",
        "ExpertStreaming",
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bars = ax.bar(models, tok_s, yerr=err, capsize=4, color=ACCENT, width=0.62)
    for bar, v, mode in zip(bars, tok_s, modes):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:g}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, v / 2, mode,
                ha="center", va="center", rotation=90, color="white",
                fontsize=8.5)
    ax.set_ylabel("decode tok/s")
    ax.set_title("Hypura on Intel Arrow Lake-U (Core Ultra 7 265U)")
    ax.set_ylim(0, max(tok_s) * 1.15)
    _save(fig, "intel_throughput.png")


def chart_budget_cliff():
    """Gemma 4 26B-A4B memory-budget sweep. findings.md §14.6 curve
    (lines 981-988). The 60x cliff at the SparseMoeMmap -> FullStreaming
    boundary."""
    budgets = [24, 16, 12, 8, 6, 4, 2, 1]
    tok_s = [8.12, 9.86, 9.97, 9.92, 9.97, 0.164, 0.163, 0.161]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(budgets, tok_s, "-o", color=ACCENT, lw=2.2, ms=7, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("memory budget (GB)")
    ax.set_ylabel("decode tok/s  (log scale)")
    ax.set_title("Gemma 4 26B-A4B: the SparseMoeMmap budget cliff")
    ax.invert_xaxis()
    # annotate the cliff between 6 GB and 4 GB
    ax.axvspan(5, 4.0, color=WARN, alpha=0.10)
    ax.annotate(
        "60x cliff\nSparseMoeMmap -> FullStreaming\n(9.97 -> 0.16 tok/s)",
        xy=(4, 0.164), xytext=(8.5, 0.6),
        fontsize=9, color=WARN,
        arrowprops=dict(arrowstyle="->", color=WARN, lw=1.5),
    )
    ax.annotate("flat ~10 tok/s plateau (6-16 GB)", xy=(10, 9.95),
                xytext=(15, 3.2), fontsize=9, color=GOOD,
                arrowprops=dict(arrowstyle="->", color=GOOD, lw=1.3))
    _save(fig, "intel_budget_cliff.png")


def chart_vs_stock():
    """Hypura vs stock llama.cpp CPU decode. findings.md §12 (lines 543-546):
    Gemma 4 26B-A4B 6.70 -> 8.4 sustained (1.25x)."""
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    labels = ["stock\nllama.cpp", "Hypura"]
    vals = [6.70, 8.4]
    errs = [0.11, 0]
    bars = ax.bar(labels, vals, yerr=errs, capsize=5,
                  color=[MUTED, ACCENT], width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:g}",
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("decode tok/s")
    ax.set_title("Gemma 4 26B-A4B, CPU+MKL\nHypura 1.25x faster than stock")
    ax.set_ylim(0, 10)
    _save(fig, "intel_vs_stock.png")


def chart_ppl_parity():
    """Quality equivalence: stock-lib vs hypura-lib perplexity (same binary,
    LD_LIBRARY_PATH swap). findings.md §post-Phase-7 table (lines 249-250)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    groups = ["Gemma 3 1B\n(20 chunks)", "Gemma 3 4B\n(10 chunks)"]
    stock = [34.9339, 20.0135]
    stock_e = [1.837, 1.514]
    hyp = [34.8896, 20.2304]
    hyp_e = [1.835, 1.541]
    x = range(len(groups))
    w = 0.34
    ax.bar([i - w / 2 for i in x], stock, w, yerr=stock_e, capsize=5,
           label="stock libggml", color=MUTED)
    ax.bar([i + w / 2 for i in x], hyp, w, yerr=hyp_e, capsize=5,
           label="hypura libggml", color=ACCENT)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylabel("perplexity (wikitext-2, lower=better)")
    ax.set_title("CPU forward-pass parity\nΔPPL within stderr (0.044 / 0.217)")
    ax.legend(frameon=False)
    _save(fig, "intel_ppl_parity.png")


if __name__ == "__main__":
    chart_throughput()
    chart_budget_cliff()
    chart_vs_stock()
    chart_ppl_parity()
    print("done")
