"""Shared publication plotting helpers."""

from pathlib import Path

import matplotlib.pyplot as plt


TRAIT_COLORS = {
    "openness": "#4C72B0",
    "conscientiousness": "#55A868",
    "extraversion": "#C44E52",
    "agreeableness": "#8172B3",
    "neuroticism": "#CCB974",
}

TRAIT_ABBREVIATIONS = {
    "openness": "O",
    "conscientiousness": "C",
    "extraversion": "E",
    "agreeableness": "A",
    "neuroticism": "N",
}


def setup_paper_style():
    """Apply a compact style tuned for LaTeX figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.2,
        }
    )


def save_figure(fig, output_path, dpi=300):
    """Save a bitmap and a vector PDF sibling for paper inclusion."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if output_path.suffix.lower() != ".pdf":
        fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    return str(output_path)


def simplify_feature_name(name):
    """Compress long eGeMAPS names for axis labels."""
    # Direct mappings for top features to be extremely clear and professional
    mappings = {
        "loudnessPeaksPerSec": "Loudness peaks/sec",
        "StddevUnvoicedSegmentLength": "Unvoiced segment duration SD",
        "MeanUnvoicedSegmentLength": "Unvoiced segment duration mean",
        "F2frequency_sma3nz_stddevNorm": "F2 frequency CV",
        "F0semitoneFrom27.5Hz_sma3nz_percentile50.0": "Pitch median (F0)",
        "loudness_sma3_percentile20.0": "Loudness 20th percentile",
        "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": "Pitch CV (F0)",
        "mfcc1V_sma3nz_stddevNorm": "MFCC 1 voiced CV",
        "loudness_sma3_meanRisingSlope": "Loudness mean rising slope",
        "mfcc1_sma3_stddevNorm": "MFCC 1 CV",
        "shimmerLocaldB_sma3nz_amean": "Shimmer mean (dB)",
        "slopeUV500-1500_sma3nz_amean": "Spectral slope (500-1500 Hz) mean",
        "F0semitoneFrom27.5Hz_sma3nz_percentile80.0": "Pitch 80th percentile (F0)",
        "F0semitoneFrom27.5Hz_sma3nz_amean": "Pitch mean (F0)",
    }
    if name in mappings:
        return mappings[name]

    # Fallback to general replacements
    replacements = [
        ("F0semitoneFrom27.5Hz", "F0"),
        ("loudness_sma3", "loudness"),
        ("shimmerLocaldB_sma3nz", "shimmer"),
        ("slopeUV500-1500_sma3nz", "UV slope 500-1500"),
        ("StddevUnvoicedSegmentLength", "unvoiced seg. sd"),
        ("MeanUnvoicedSegmentLength", "unvoiced seg. mean"),
        ("F2frequency_sma3nz", "F2 frequency"),
        ("F3bandwidth_sma3nz", "F3 bandwidth"),
        ("_stddevNorm", " CV"),
        ("_amean", " mean"),
        ("_percentile", " p"),
        ("_pctlrange0-2", " pctl range"),
        ("loudnessPeaksPerSec", "loudness peaks/sec"),
    ]
    short = name
    for old, new in replacements:
        short = short.replace(old, new)
    short = short.replace("_", " ")
    return short
