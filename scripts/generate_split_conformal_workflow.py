"""
Generate a clean paper-ready split conformal workflow diagram.

The diagram keeps the main algorithm as a single left-to-right flow and places
the constant/adaptive score definitions in compact lanes below it.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kaf10-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting.paper import save_figure, setup_paper_style


def add_box(ax, xy, width, height, title, subtitle=None, *, face="#F7F8FA", edge="#2F3A4A"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.95,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height * (0.60 if subtitle else 0.5),
        title,
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color="#111827",
    )
    if subtitle:
        ax.text(
            x + width / 2,
            y + height * 0.33,
            subtitle,
            ha="center",
            va="center",
            fontsize=5.7,
            color="#4B5563",
        )
    return patch


def add_formula_box(ax, xy, width, height, label, formula, output, *, face="#FFFFFF", edge="#CBD5E1"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.010,rounding_size=0.012",
        linewidth=0.75,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + 0.018, y + height * 0.67, label, ha="left", va="center", fontsize=5.7, fontweight="bold", color="#2F5D7C")
    ax.text(x + width * 0.40, y + height * 0.67, formula, ha="center", va="center", fontsize=6.0, color="#111827")
    ax.text(x + width * 0.76, y + height * 0.67, r"$\Longrightarrow$", ha="center", va="center", fontsize=6.0, color="#4B5563")
    ax.text(x + width * 0.90, y + height * 0.67, output, ha="center", va="center", fontsize=6.0, color="#111827")
    ax.text(
        x + width / 2,
        y + height * 0.28,
        "calibration scores determine the test-time interval width",
        ha="center",
        va="center",
        fontsize=5.2,
        color="#6B7280",
    )
    return patch


def add_arrow(ax, start, end, *, color="#4B5563", lw=1.05):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=lw,
        color=color,
        shrinkA=2,
        shrinkB=2,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)


def main():
    setup_paper_style()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.grid": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )

    fig, ax = plt.subplots(figsize=(6.9, 2.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    edge = "#2F3A4A"
    fill = "#F7F8FA"
    accent_fill = "#EAF2F8"
    output_fill = "#F4F6F8"

    y = 0.56
    h = 0.22
    width = 0.15
    xs = [0.055, 0.305, 0.555, 0.795]

    boxes = [
        add_box(ax, (xs[0], y), width, h, "Train", r"fit $\hat{f}(x)$", face=fill, edge=edge),
        add_box(ax, (xs[1], y), width, h, "Calibrate", "score residuals", face=accent_fill, edge=edge),
        add_box(ax, (xs[2], y), width, h, "Quantile", r"estimate $\hat{q}$", face=fill, edge=edge),
        add_box(ax, (xs[3], y), width, h, "Predict", "interval for test point", face=output_fill, edge=edge),
    ]

    for left, right in zip(boxes[:-1], boxes[1:]):
        add_arrow(
            ax,
            (left.get_x() + left.get_width(), y + h / 2),
            (right.get_x(), y + h / 2),
        )

    ax.text(
        0.5,
        0.88,
        "Split conformal calibration uses held-out residuals to choose a finite-sample safety margin",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#2F5D7C",
    )
    ax.plot([0.16, 0.84], [0.84, 0.84], color="#2F5D7C", lw=0.9, solid_capstyle="round")

    add_formula_box(
        ax,
        (0.085, 0.275),
        0.83,
        0.115,
        "constant",
        r"$s_i=|y_i-\hat{f}(x_i)|$",
        r"$[\hat{f}(x)\pm\hat{q}]$",
    )
    add_formula_box(
        ax,
        (0.085, 0.105),
        0.83,
        0.115,
        "adaptive",
        r"$s_i^{\mathrm{adap}}=|y_i-\hat{f}(x_i)|/u(x_i)$",
        r"$[\hat{f}(x)\pm\hat{q}^{\mathrm{adap}}u(x)]$",
    )

    ax.text(
        0.5,
        0.035,
        "Validity is marginal under exchangeability; adaptivity changes interval width, not the coverage target.",
        ha="center",
        va="center",
        fontsize=5.6,
        color="#4B5563",
    )

    output_path = REPO_ROOT / "figures" / "model_results" / "split_conformal_workflow.png"
    save_figure(fig, output_path)
    plt.close(fig)
    print(f"Generated {output_path}")


if __name__ == "__main__":
    main()
