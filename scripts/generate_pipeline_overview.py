"""
Generate a clean paper-ready overview of the audio-only personality pipeline.

The figure is intentionally restrained: one accent colour, light stage boxes,
and short labels that remain readable when included at text width.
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
    """Add a rounded process box with a title and optional subtitle."""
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
        y + height * (0.58 if subtitle else 0.5),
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
            y + height * 0.31,
            subtitle,
            ha="center",
            va="center",
            fontsize=5.7,
            color="#4B5563",
        )
    return patch


def add_arrow(ax, start, end, *, color="#4B5563", lw=1.1):
    """Draw a compact arrow between two points in axis coordinates."""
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


def add_group_label(ax, x0, x1, y, label, *, color="#2F5D7C"):
    ax.plot([x0, x1], [y, y], color=color, lw=0.9, solid_capstyle="round")
    ax.text((x0 + x1) / 2, y + 0.025, label, ha="center", va="bottom", fontsize=5.7, color=color)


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

    fig, ax = plt.subplots(figsize=(6.9, 1.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    edge = "#2F3A4A"
    fill = "#F7F8FA"
    accent_fill = "#EAF2F8"
    output_fill = "#F4F6F8"

    y = 0.34
    h = 0.27
    width = 0.12
    xs = [0.035, 0.195, 0.355, 0.515, 0.675, 0.835]

    boxes = [
        add_box(ax, (xs[0], y), width, h, "Audio", "15 s WAV", face=fill, edge=edge),
        add_box(ax, (xs[1], y), width, h, "openSMILE", "eGeMAPSv02", face=fill, edge=edge),
        add_box(ax, (xs[2], y), width, h, "Features", r"$x \in \mathbb{R}^{88}$", face=accent_fill, edge=edge),
        add_box(ax, (xs[3], y), width, h, "CatBoost", "5 trait models", face=fill, edge=edge),
        add_box(ax, (xs[4], y), width, h, "Conformal", "calibration", face=fill, edge=edge),
        add_box(ax, (xs[5], y), width, h, "Output", r"$\hat{y}_t,\ [l_t,u_t]$", face=output_fill, edge=edge),
    ]

    for left, right in zip(boxes[:-1], boxes[1:]):
        start = (left.get_x() + left.get_width(), y + h / 2)
        end = (right.get_x(), y + h / 2)
        add_arrow(ax, start, end)

    add_group_label(ax, xs[0], xs[2] + width, 0.76, "preprocessing")
    add_group_label(ax, xs[3], xs[3] + width, 0.76, "supervised prediction")
    add_group_label(ax, xs[4], xs[5] + width, 0.76, "calibrated inference")

    ax.text(
        xs[3] + width / 2,
        0.2,
        r"traits: $t \in \{O,C,E,A,N\}$",
        ha="center",
        va="center",
        fontsize=5.7,
        color="#4B5563",
    )
    ax.text(
        xs[4] + width,
        0.2,
        "target coverage: 90%",
        ha="center",
        va="center",
        fontsize=5.7,
        color="#4B5563",
    )

    output_path = REPO_ROOT / "figures" / "model_results" / "pipeline_overview.png"
    save_figure(fig, output_path)
    plt.close(fig)
    print(f"Generated {output_path}")


if __name__ == "__main__":
    main()
