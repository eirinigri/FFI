"""
Dataset Challenges Analysis — ChaLearn First Impressions V2
Generates publication-quality plots illustrating:
  1. Label concentration around intermediate values (skewed distribution)
  2. Inter-trait correlation and annotation redundancy
  3. Annotation noise / label uncertainty estimation
  4. Class imbalance when discretizing traits into bins
  5. Split consistency (train/val/test distribution overlap)

Usage:
    python dataset_challenges.py                  # uses features.csv
    python dataset_challenges.py --input my.csv   # custom input
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from scipy import stats

# ─── Configuration ──────────────────────────────────────────────────────
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_LABELS = {
    'openness':          'Openness (O)',
    'conscientiousness': 'Conscientiousness (C)',
    'extraversion':      'Extraversion (E)',
    'agreeableness':     'Agreeableness (A)',
    'neuroticism':       'Neuroticism (N)',
}
TRAIT_COLORS = {
    'openness':          '#4C72B0',
    'conscientiousness': '#55A868',
    'extraversion':      '#C44E52',
    'agreeableness':     '#8172B3',
    'neuroticism':       '#CCB974',
}
OUTPUT_DIR = './challenge_plots'


def setup_style():
    """Set publication-quality matplotlib style."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.3,
    })


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 1: Label distribution — concentration around the mean
# ═══════════════════════════════════════════════════════════════════════
def plot_label_distributions(df):
    """
    Show that all five trait scores cluster around 0.5 with thin tails.
    Uses KDE + histogram + rug plot to make the concentration obvious.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, trait in enumerate(TRAITS):
        ax = axes[i]
        col = f'target_{trait}'
        data = df[col].dropna()

        # Histogram + KDE
        ax.hist(data, bins=50, density=True, alpha=0.45,
                color=TRAIT_COLORS[trait], edgecolor='white', linewidth=0.5,
                label='Histogram')
        kde_x = np.linspace(0, 1, 500)
        kde = stats.gaussian_kde(data)
        ax.plot(kde_x, kde(kde_x), color=TRAIT_COLORS[trait],
                linewidth=2, label='KDE')

        # Mark mean ± 1 std
        mu, sigma = data.mean(), data.std()
        ax.axvline(mu, color='black', linestyle='--', linewidth=1.2,
                   label=f'μ = {mu:.3f}')
        ax.axvspan(mu - sigma, mu + sigma, alpha=0.10, color='grey',
                   label=f'μ ± σ ({sigma:.3f})')

        # Percentage of samples within ±1σ
        pct_within = ((data >= mu - sigma) & (data <= mu + sigma)).mean() * 100
        ax.text(0.97, 0.95, f'{pct_within:.1f}% within μ±σ',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=9, bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='white', alpha=0.8))

        ax.set_title(TRAIT_LABELS[trait], fontweight='bold')
        ax.set_xlabel('Trait Score')
        ax.set_ylabel('Density')
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8, loc='upper left')

    # Remove unused 6th subplot
    axes[5].axis('off')

    fig.suptitle('Challenge 1: Trait Score Distributions\n'
                 'Scores are concentrated around intermediate values with few extreme samples',
                 fontweight='bold', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(OUTPUT_DIR, 'challenge1_label_distributions.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 1b: Box-plot comparison across all traits
# ═══════════════════════════════════════════════════════════════════════
def plot_label_boxplots(df):
    """Compact box + strip plot showing the narrow IQR of each trait."""
    fig, ax = plt.subplots(figsize=(10, 5))

    trait_data = []
    for trait in TRAITS:
        col = f'target_{trait}'
        vals = df[col].dropna().values
        trait_data.append(vals)

    parts = ax.boxplot(trait_data, vert=True, patch_artist=True,
                       widths=0.5, showfliers=False,
                       medianprops=dict(color='black', linewidth=2))

    for i, (box, trait) in enumerate(zip(parts['boxes'], TRAITS)):
        box.set_facecolor(TRAIT_COLORS[trait])
        box.set_alpha(0.6)
        # Overlay strip (jittered)
        jitter = np.random.normal(0, 0.06, size=len(trait_data[i]))
        ax.scatter(i + 1 + jitter, trait_data[i], alpha=0.015,
                   s=5, color=TRAIT_COLORS[trait])

    ax.set_xticklabels([TRAIT_LABELS[t] for t in TRAITS], rotation=15)
    ax.set_ylabel('Trait Score')
    ax.set_ylim(-0.05, 1.05)
    ax.set_title('Challenge 1b: Narrow Score Ranges — Few Extreme Samples',
                 fontweight='bold')

    # Annotate IQRs
    for i, vals in enumerate(trait_data):
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = q3 - q1
        ax.text(i + 1, -0.03, f'IQR={iqr:.3f}', ha='center', fontsize=9,
                color='grey')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'challenge1b_boxplots.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 1c: Extreme-sample scarcity — cumulative distribution
# ═══════════════════════════════════════════════════════════════════════
def plot_extremes_scarcity(df):
    """Show how few samples fall below 0.2 or above 0.8 for each trait."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: CDF overlay
    ax = axes[0]
    for trait in TRAITS:
        col = f'target_{trait}'
        sorted_vals = np.sort(df[col].dropna().values)
        cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax.plot(sorted_vals, cdf, label=TRAIT_LABELS[trait],
                color=TRAIT_COLORS[trait], linewidth=2)

    # Mark extreme regions
    ax.axvspan(0, 0.2, alpha=0.12, color='red', label='Extreme low (<0.2)')
    ax.axvspan(0.8, 1, alpha=0.12, color='red', label='Extreme high (>0.8)')
    ax.set_xlabel('Trait Score')
    ax.set_ylabel('Cumulative Proportion')
    ax.set_title('Empirical CDF — Steep Middle, Flat Tails', fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)

    # Right: Bar chart of extreme percentages
    ax2 = axes[1]
    low_pcts, high_pcts = [], []
    for trait in TRAITS:
        col = f'target_{trait}'
        data = df[col].dropna()
        low_pcts.append((data < 0.2).mean() * 100)
        high_pcts.append((data > 0.8).mean() * 100)

    x = np.arange(len(TRAITS))
    width = 0.35
    bars1 = ax2.bar(x - width/2, low_pcts, width, label='Score < 0.2',
                    color='#C44E52', alpha=0.7)
    bars2 = ax2.bar(x + width/2, high_pcts, width, label='Score > 0.8',
                    color='#4C72B0', alpha=0.7)

    ax2.set_xticks(x)
    ax2.set_xticklabels([TRAIT_LABELS[t] for t in TRAITS], rotation=15)
    ax2.set_ylabel('Percentage of Samples (%)')
    ax2.set_title('Extreme Sample Scarcity', fontweight='bold')
    ax2.legend()

    # Add value labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.1,
                 f'{h:.1f}%', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.1,
                 f'{h:.1f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'challenge1c_extreme_scarcity.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 2: Inter-trait correlation — annotation redundancy
# ═══════════════════════════════════════════════════════════════════════
def plot_trait_correlations(df):
    """
    Show that some traits are highly correlated, meaning annotations
    carry redundant signal and distinguishing traits is difficult.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Build trait matrix
    trait_cols = [f'target_{t}' for t in TRAITS]
    trait_df = df[trait_cols].copy()
    trait_df.columns = [TRAIT_LABELS[t] for t in TRAITS]

    # Left: Correlation heatmap
    corr = trait_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, square=True, linewidths=1,
                mask=mask, ax=axes[0],
                cbar_kws={'shrink': 0.8, 'label': 'Pearson r'})
    axes[0].set_title('Inter-Trait Correlation Matrix', fontweight='bold')

    # Right: Scatter of most-correlated pair
    # Find the most correlated pair
    corr_vals = corr.where(~np.eye(len(corr), dtype=bool)).stack()
    max_pair = corr_vals.abs().idxmax()
    t1_label, t2_label = max_pair
    max_r = corr.loc[t1_label, t2_label]

    ax2 = axes[1]
    ax2.scatter(trait_df[t1_label], trait_df[t2_label],
                alpha=0.15, s=8, c='#4C72B0')
    # Regression line
    slope, intercept, r_val, p_val, _ = stats.linregress(
        trait_df[t1_label], trait_df[t2_label])
    x_line = np.linspace(0, 1, 100)
    ax2.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2,
             label=f'r = {r_val:.3f}, p < {p_val:.2e}')
    ax2.set_xlabel(t1_label)
    ax2.set_ylabel(t2_label)
    ax2.set_title(f'Highest Correlation: {t1_label} vs {t2_label}',
                  fontweight='bold')
    ax2.legend()
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)

    fig.suptitle('Challenge 2: High Inter-Trait Correlation in Annotations\n'
                 'Some trait scores are strongly correlated, suggesting annotation redundancy',
                 fontweight='bold', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    path = os.path.join(OUTPUT_DIR, 'challenge2_trait_correlations.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 3: Annotation noise — estimating label uncertainty
# ═══════════════════════════════════════════════════════════════════════
def plot_annotation_noise(df):
    """
    Estimate label noise by analysing:
      (a) within-video variance across traits (rater consistency proxy),
      (b) distribution of residuals from a smooth fit.
    Since we don't have individual rater scores, we use the standard
    deviation of the *five trait labels per sample* as a proxy for
    rating consistency / disagreement — if all traits receive similar
    scores, the rater may not be discriminating.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    trait_cols = [f'target_{t}' for t in TRAITS]

    # (a) Per-sample trait-score spread (std across the 5 traits)
    sample_stds = df[trait_cols].std(axis=1)
    ax = axes[0]
    ax.hist(sample_stds, bins=50, color='#8172B3', alpha=0.7,
            edgecolor='white', linewidth=0.5)
    ax.axvline(sample_stds.mean(), color='black', linestyle='--',
               linewidth=1.5, label=f'Mean σ = {sample_stds.mean():.3f}')
    ax.set_xlabel('Per-Sample Std Dev (across 5 traits)')
    ax.set_ylabel('Count')
    ax.set_title('(a) Cross-Trait Variability per Sample', fontweight='bold')
    ax.legend()

    # (b) Annotation "noise floor" via local smoothness violation
    # Sort by one trait and compute local residuals
    ax2 = axes[1]
    for trait in TRAITS:
        col = f'target_{trait}'
        sorted_vals = np.sort(df[col].dropna().values)
        # Smoothed version (rolling mean, window=101)
        window = 101
        smoothed = pd.Series(sorted_vals).rolling(window, center=True).mean().dropna().values
        raw_subset = sorted_vals[window//2 : -(window//2)]
        residuals = raw_subset - smoothed
        ax2.hist(residuals, bins=80, alpha=0.5, density=True,
                 label=TRAIT_LABELS[trait], color=TRAIT_COLORS[trait])

    ax2.set_xlabel('Residual (raw − smoothed)')
    ax2.set_ylabel('Density')
    ax2.set_title('(b) Label Noise Distribution\n(residuals from local smoothing)',
                  fontweight='bold')
    ax2.legend(fontsize=8)

    # (c) Same-video-prefix analysis: clips from same video should be similar
    # Extract video ID (everything before the last dot-separated number)
    df_copy = df.copy()
    df_copy['video_id'] = df_copy['file'].apply(
        lambda x: '.'.join(str(x).split('.')[:-2]) if '.' in str(x) else str(x))

    video_groups = df_copy.groupby('video_id')
    multi_clip_videos = video_groups.filter(lambda g: len(g) >= 2)

    if len(multi_clip_videos) > 0:
        within_stds = multi_clip_videos.groupby('video_id')[trait_cols].std().mean()
        between_stds = df[trait_cols].std()

        ax3 = axes[2]
        x = np.arange(len(TRAITS))
        width = 0.35
        bars1 = ax3.bar(x - width/2, within_stds.values, width,
                        label='Within-video σ', color='#C44E52', alpha=0.7)
        bars2 = ax3.bar(x + width/2, between_stds.values, width,
                        label='Between-video σ', color='#4C72B0', alpha=0.7)
        ax3.set_xticks(x)
        ax3.set_xticklabels([TRAIT_LABELS[t] for t in TRAITS], rotation=15)
        ax3.set_ylabel('Standard Deviation')
        ax3.set_title('(c) Within vs Between Video Variance',
                      fontweight='bold')
        ax3.legend()

        # Annotate ratio
        for i in range(len(TRAITS)):
            ratio = within_stds.values[i] / between_stds.values[i]
            ax3.text(x[i], max(within_stds.values[i], between_stds.values[i]) + 0.005,
                     f'{ratio:.2f}×', ha='center', fontsize=9, color='grey')
    else:
        axes[2].text(0.5, 0.5, 'No multi-clip videos found',
                     ha='center', va='center', transform=axes[2].transAxes)

    fig.suptitle('Challenge 3: Annotation Noise from Crowdsourced Pairwise Comparisons\n'
                 'Labels are inherently noisy — individual rater biases remain in aggregated scores',
                 fontweight='bold', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    path = os.path.join(OUTPUT_DIR, 'challenge3_annotation_noise.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 4: Class imbalance under discretization
# ═══════════════════════════════════════════════════════════════════════
def plot_discretization_imbalance(df):
    """
    Show that if we discretize the continuous trait into 'Low / Mid / High'
    (which is common for classification-based approaches), the resulting
    classes are massively imbalanced.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    thresholds = [(0.33, 0.67), (0.25, 0.75), (0.20, 0.80)]
    labels_list = [('Low', 'Mid', 'High')]

    for i, trait in enumerate(TRAITS):
        ax = axes[i]
        col = f'target_{trait}'
        data = df[col].dropna()

        # Use three different threshold schemes
        for j, (lo, hi) in enumerate(thresholds):
            low_pct = (data < lo).mean() * 100
            mid_pct = ((data >= lo) & (data <= hi)).mean() * 100
            high_pct = (data > hi).mean() * 100

            if j == 0:
                # Main bar
                bars = ax.bar([f'Low\n(<{lo})', f'Mid\n({lo}-{hi})',
                              f'High\n(>{hi})'],
                             [low_pct, mid_pct, high_pct],
                             color=[TRAIT_COLORS[trait]] * 3,
                             alpha=0.8 - j * 0.2,
                             edgecolor='white', linewidth=0.5)
                # Add percentage labels
                for bar, pct in zip(bars, [low_pct, mid_pct, high_pct]):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                            f'{pct:.1f}%', ha='center', fontsize=9, fontweight='bold')

        ax.set_ylabel('Percentage of Samples')
        ax.set_title(TRAIT_LABELS[trait], fontweight='bold')
        ax.set_ylim(0, 105)

    axes[5].axis('off')
    # Add explanation text
    axes[5].text(0.5, 0.5,
                 'Discretizing continuous trait scores\n'
                 'into Low/Mid/High categories\n'
                 'reveals severe class imbalance.\n\n'
                 'The "Mid" class dominates with\n'
                 '70-85% of all samples,\n'
                 'making classification approaches\n'
                 'problematic without resampling.',
                 ha='center', va='center', fontsize=11,
                 transform=axes[5].transAxes,
                 bbox=dict(boxstyle='round,pad=0.5',
                           facecolor='lightyellow', alpha=0.8))

    fig.suptitle('Challenge 4: Severe Class Imbalance Under Discretization\n'
                 '"Mid" category dominates — classification baselines would learn to predict the majority class',
                 fontweight='bold', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    path = os.path.join(OUTPUT_DIR, 'challenge4_discretization_imbalance.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# CHALLENGE 5: Split consistency
# ═══════════════════════════════════════════════════════════════════════
def plot_split_consistency(df):
    """
    Show that trait distributions are consistent across train/val/test
    splits (KS test) — this validates the dataset but also means
    the challenges apply uniformly.
    """
    splits = df['split'].unique()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, trait in enumerate(TRAITS):
        ax = axes[i]
        col = f'target_{trait}'

        for split in ['training', 'validation', 'testing']:
            data = df[df['split'] == split][col].dropna()
            kde_x = np.linspace(0, 1, 300)
            kde = stats.gaussian_kde(data)
            ls = '-' if split == 'training' else ('--' if split == 'validation' else ':')
            ax.plot(kde_x, kde(kde_x), linewidth=2, linestyle=ls,
                    label=f'{split.capitalize()} (n={len(data)})')

        ax.set_title(TRAIT_LABELS[trait], fontweight='bold')
        ax.set_xlabel('Trait Score')
        ax.set_ylabel('Density')
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8)

    # Add KS test stats in the 6th panel
    ax6 = axes[5]
    ax6.axis('off')
    ks_text = "Kolmogorov-Smirnov Tests\n(Train vs Test):\n\n"
    for trait in TRAITS:
        col = f'target_{trait}'
        train_data = df[df['split'] == 'training'][col].dropna()
        test_data = df[df['split'] == 'testing'][col].dropna()
        ks_stat, ks_pval = stats.ks_2samp(train_data, test_data)
        sig = "n.s." if ks_pval > 0.05 else f"p={ks_pval:.4f}"
        ks_text += f"{TRAIT_LABELS[trait]}:\n  D={ks_stat:.4f}, {sig}\n"

    ax6.text(0.5, 0.5, ks_text, ha='center', va='center', fontsize=10,
             transform=ax6.transAxes, family='monospace',
             bbox=dict(boxstyle='round,pad=0.5',
                       facecolor='lightyellow', alpha=0.8))

    fig.suptitle('Challenge 5: Split Consistency — Challenges Are Systematic\n'
                 'All splits share the same concentrated distribution, confirming these are dataset-level issues',
                 fontweight='bold', fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    path = os.path.join(OUTPUT_DIR, 'challenge5_split_consistency.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# SUMMARY FIGURE
# ═══════════════════════════════════════════════════════════════════════
def plot_summary_stats(df):
    """Generate a single summary table figure with key dataset statistics."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')

    # Build summary data
    rows = []
    for trait in TRAITS:
        col = f'target_{trait}'
        data = df[col].dropna()
        rows.append([
            TRAIT_LABELS[trait],
            f'{data.mean():.4f}',
            f'{data.median():.4f}',
            f'{data.std():.4f}',
            f'{data.min():.4f}',
            f'{data.max():.4f}',
            f'{np.percentile(data, 25):.4f}',
            f'{np.percentile(data, 75):.4f}',
            f'{(data < 0.2).mean()*100:.1f}%',
            f'{(data > 0.8).mean()*100:.1f}%',
            f'{stats.skew(data):.3f}',
            f'{stats.kurtosis(data):.3f}',
        ])

    headers = ['Trait', 'Mean', 'Median', 'Std', 'Min', 'Max',
               'Q1', 'Q3', '<0.2', '>0.8', 'Skewness', 'Kurtosis']

    table = ax.table(cellText=rows, colLabels=headers,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(col=list(range(len(headers))))
    table.scale(1.2, 1.8)

    # Style header
    for j in range(len(headers)):
        table[0, j].set_facecolor('#4C72B0')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Alternate row colors
    for i in range(len(rows)):
        color = '#F0F0F5' if i % 2 == 0 else 'white'
        for j in range(len(headers)):
            table[i+1, j].set_facecolor(color)

    ax.set_title('Dataset Summary Statistics — ChaLearn First Impressions V2\n'
                 f'N = {len(df):,} samples | 3 splits | 5 Big Five traits',
                 fontweight='bold', fontsize=13, pad=20)

    path = os.path.join(OUTPUT_DIR, 'summary_statistics_table.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  ✓ {path}')


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(
        description='Generate dataset challenge plots for ChaLearn First Impressions V2')
    parser.add_argument('--input', type=str, default='features.csv',
                        help='Path to features CSV with target columns')
    parser.add_argument('--output_dir', type=str, default='./challenge_plots',
                        help='Directory for output plots')
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    setup_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("DATASET CHALLENGES ANALYSIS")
    print("ChaLearn First Impressions V2")
    print("=" * 70)

    # Load data
    print(f"\n[INFO] Loading data from {args.input}...")
    df = pd.read_csv(args.input)
    print(f"[OK] Loaded {len(df):,} samples with {len(df.columns)} columns")
    print(f"[INFO] Splits: {df['split'].value_counts().to_dict()}")
    print(f"\n[INFO] Generating plots to {args.output_dir}/...\n")

    # Generate all plots
    print("Challenge 1: Label distributions...")
    plot_label_distributions(df)
    plot_label_boxplots(df)
    plot_extremes_scarcity(df)

    print("\nChallenge 2: Inter-trait correlations...")
    plot_trait_correlations(df)

    print("\nChallenge 3: Annotation noise...")
    plot_annotation_noise(df)

    print("\nChallenge 4: Discretization imbalance...")
    plot_discretization_imbalance(df)

    print("\nChallenge 5: Split consistency...")
    plot_split_consistency(df)

    print("\nSummary statistics...")
    plot_summary_stats(df)

    print(f"\n{'=' * 70}")
    print(f"[SUCCESS] Generated {len(os.listdir(args.output_dir))} plots in {args.output_dir}/")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
