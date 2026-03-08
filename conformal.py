"""
Conformal Prediction Module for Personality Recognition
Provides distribution-free prediction intervals for Big-5 trait predictions.

Based on: Angelopoulos & Bates (2022), "A Gentle Introduction to Conformal
Prediction and Distribution-Free Uncertainty Quantification" (arXiv:2107.07511v6).

Phase 1: Constant-width conformal intervals using absolute residual scores.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_ALPHA = 0.10
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


# ─────────────────────────────────────────────────────────────────────────────
# Score Functions
# ─────────────────────────────────────────────────────────────────────────────

def absolute_residual_score(y_true, y_pred):
    """Compute absolute residual conformal scores: s(x, y) = |y - f̂(x)|."""
    return np.abs(np.asarray(y_true) - np.asarray(y_pred))


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────

def compute_quantile(scores, alpha):
    """Compute the conformal quantile q̂ = ⌈(n+1)(1−α)⌉/n quantile of scores."""
    scores = np.asarray(scores)
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    # Clip to [0, 1] — when alpha is very small, q_level can exceed 1
    q_level = min(q_level, 1.0)
    q_hat = np.quantile(scores, q_level, method='higher')
    return float(q_hat)


def calibrate_constant(y_true, y_pred, alpha=DEFAULT_ALPHA):
    """Calibrate constant-width conformal intervals using absolute residual scores."""
    scores = absolute_residual_score(y_true, y_pred)
    q_hat = compute_quantile(scores, alpha)
    return {
        'q_hat': q_hat,
        'alpha': alpha,
        'n_cal': len(y_true),
        'method': 'constant',
        'mean_score': float(np.mean(scores)),
        'median_score': float(np.median(scores)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Prediction Intervals
# ─────────────────────────────────────────────────────────────────────────────

def predict_constant_interval(y_pred, q_hat):
    """Compute constant-width conformal intervals, clipped to [0, 1]."""
    y_pred = np.asarray(y_pred)
    lower = np.clip(y_pred - q_hat, 0.0, 1.0)
    upper = np.clip(y_pred + q_hat, 0.0, 1.0)
    return lower, upper


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def empirical_coverage(y_true, lower, upper):
    """Compute the fraction of true values that fall within [lower, upper]."""
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    covered = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(covered))


def mean_interval_width(lower, upper):
    """Compute the mean width of prediction intervals."""
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def size_stratified_coverage(y_true, lower, upper, n_bins=5):
    """Compute size-stratified coverage (SSC) metric from Section 3.1 of the paper."""
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    widths = upper - lower
    covered = (y_true >= lower) & (y_true <= upper)

    # Bin by interval width
    try:
        bin_edges = np.quantile(widths, np.linspace(0, 1, n_bins + 1))
        # Make edges unique to avoid empty bins
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            # All intervals have the same width (constant method)
            return float(np.mean(covered))
        bin_indices = np.digitize(widths, bin_edges[1:-1])
    except Exception:
        return float(np.mean(covered))

    min_coverage = 1.0
    for b in range(len(bin_edges) - 1):
        mask = bin_indices == b
        if np.sum(mask) > 0:
            group_cov = float(np.mean(covered[mask]))
            min_coverage = min(min_coverage, group_cov)

    return min_coverage


def coverage_correctness_check(scores, alpha, n_cal, R=1000, random_seed=42):
    """Run R random cal/val splits and return empirical coverage distribution.

    This implements the check from Section 3.3 of the paper. We cache all
    conformal scores first, then shuffle and split R times for efficiency.
    """
    rng = np.random.RandomState(random_seed)
    scores = np.asarray(scores)
    n_total = len(scores)
    n_val = n_total - n_cal

    if n_val < 1 or n_cal < 1:
        print("[WARN] Not enough data for coverage correctness check")
        return np.array([])

    coverages = np.zeros(R)
    for r in range(R):
        rng.shuffle(scores)
        cal_scores = scores[:n_cal]
        val_scores = scores[n_cal:]
        q_hat = compute_quantile(cal_scores, alpha)
        coverages[r] = float(np.mean(val_scores <= q_hat))

    return coverages


def calibration_size_sensitivity(scores, alpha, sizes=None, R=100, random_seed=42):
    """Evaluate how calibration set size affects coverage stability."""
    rng = np.random.RandomState(random_seed)
    scores = np.asarray(scores)
    n_total = len(scores)

    if sizes is None:
        sizes = [100, 200, 500, 750, 1000, 1500, 2000]
    sizes = [s for s in sizes if s < n_total - 10]

    results = {}
    for n_cal in sizes:
        coverages = np.zeros(R)
        for r in range(R):
            idx = rng.permutation(n_total)
            cal_scores = scores[idx[:n_cal]]
            val_scores = scores[idx[n_cal:]]
            q_hat = compute_quantile(cal_scores, alpha)
            coverages[r] = float(np.mean(val_scores <= q_hat))
        results[n_cal] = {
            'mean_coverage': float(np.mean(coverages)),
            'std_coverage': float(np.std(coverages)),
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_coverage_histogram(coverages, alpha, n_cal, output_dir):
    """Plot histogram of empirical coverages with theoretical Beta overlay."""
    plt.figure(figsize=(8, 5))

    plt.hist(coverages, bins=40, density=True, alpha=0.7, edgecolor='black',
             label=f'Empirical (R={len(coverages)})')

    # Theoretical Beta distribution: Beta(n+1-l, l) where l = floor((n+1)*alpha)
    l_param = int(np.floor((n_cal + 1) * alpha))
    a_param = n_cal + 1 - l_param
    b_param = l_param
    if a_param > 0 and b_param > 0:
        x = np.linspace(
            max(0, 1 - alpha - 0.1),
            min(1, 1 - alpha + 0.1),
            200
        )
        pdf = beta_dist.pdf(x, a_param, b_param)
        plt.plot(x, pdf, 'r-', linewidth=2,
                 label=f'Beta({a_param}, {b_param}) theoretical')

    plt.axvline(x=1 - alpha, color='green', linestyle='--', linewidth=2,
                label=f'Target: {1 - alpha:.2f}')
    plt.axvline(x=np.mean(coverages), color='blue', linestyle=':',
                linewidth=2, label=f'Mean: {np.mean(coverages):.4f}')

    plt.xlabel('Coverage', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title(f'Coverage Correctness Check (n_cal={n_cal}, α={alpha})', fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'conformal_coverage_histogram.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}")
    return plot_path


def plot_interval_widths(width_dict, output_dir):
    """Plot histogram of interval widths per trait."""
    n_traits = len(width_dict)
    fig, axes = plt.subplots(1, n_traits, figsize=(4 * n_traits, 4), sharey=True)
    if n_traits == 1:
        axes = [axes]

    for ax, (trait, widths) in zip(axes, width_dict.items()):
        # For constant-width intervals all widths may be identical (or near-
        # identical after clipping).  Use 'auto' bins and fall back to a bar
        # chart when there is effectively a single unique value.
        unique_widths = np.unique(np.round(widths, 6))
        if len(unique_widths) <= 3:
            # Too few unique values for a meaningful histogram — use bar chart
            vals, counts = np.unique(np.round(widths, 4), return_counts=True)
            ax.bar(vals, counts, width=max(0.005, np.ptp(vals) * 0.3 if len(vals) > 1 else 0.01),
                   edgecolor='black', alpha=0.7, color='steelblue')
        else:
            ax.hist(widths, bins='auto', edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(x=np.mean(widths), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(widths):.3f}')
        ax.set_xlabel('Interval Width')
        ax.set_title(f'{trait.capitalize()}')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel('Frequency')
    plt.suptitle('Conformal Interval Width Distribution', fontsize=13)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'conformal_interval_widths.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}")
    return plot_path


def plot_intervals_example(y_true, y_pred, lower, upper, trait, output_dir,
                           n_show=80):
    """Plot a sorted sample of predictions with conformal intervals."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    lower = np.asarray(lower)
    upper = np.asarray(upper)

    # Take a random subset, then sort by predicted value for readability
    rng = np.random.RandomState(42)
    n_show = min(n_show, len(y_true))
    idx = rng.choice(len(y_true), n_show, replace=False)
    sort_order = np.argsort(y_pred[idx])
    idx = idx[sort_order]

    x_axis = np.arange(n_show)
    covered = (y_true[idx] >= lower[idx]) & (y_true[idx] <= upper[idx])
    coverage = np.mean(covered)

    plt.figure(figsize=(14, 5))

    # Intervals as shaded region
    plt.fill_between(x_axis, lower[idx], upper[idx], alpha=0.25, color='steelblue',
                     label='90% Prediction Interval')
    plt.plot(x_axis, y_pred[idx], 'b-', linewidth=1.2, label='Predicted')
    plt.scatter(x_axis[covered], y_true[idx][covered], color='green', s=18,
                zorder=5, label=f'Covered ({np.sum(covered)}/{n_show})')
    plt.scatter(x_axis[~covered], y_true[idx][~covered], color='red', s=25,
                marker='x', zorder=5, label=f'Missed ({np.sum(~covered)}/{n_show})')

    plt.xlabel('Sample (sorted by prediction)', fontsize=11)
    plt.ylabel('Trait Score', fontsize=11)
    plt.title(f'{trait.capitalize()} — Conformal Intervals (coverage={coverage:.1%})',
              fontsize=13)
    plt.ylim(-0.05, 1.05)
    plt.legend(fontsize=9, loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, f'conformal_intervals_{trait}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def plot_calibration_size_sensitivity(sensitivity_results, alpha, output_dir):
    """Plot coverage ± std as a function of calibration set size."""
    sizes = sorted(sensitivity_results.keys())
    means = [sensitivity_results[s]['mean_coverage'] for s in sizes]
    stds = [sensitivity_results[s]['std_coverage'] for s in sizes]

    plt.figure(figsize=(8, 5))
    plt.errorbar(sizes, means, yerr=stds, fmt='o-', capsize=4, color='steelblue',
                 linewidth=1.5, label='Coverage ± 1 std')
    plt.axhline(y=1 - alpha, color='green', linestyle='--', linewidth=2,
                label=f'Target: {1 - alpha:.2f}')
    plt.fill_between(sizes,
                     [1 - alpha - 0.015] * len(sizes),
                     [1 - alpha + 0.015] * len(sizes),
                     alpha=0.15, color='green', label='±1.5% tolerance')

    plt.xlabel('Calibration Set Size (n)', fontsize=12)
    plt.ylabel('Empirical Coverage', fontsize=12)
    plt.title(f'Coverage vs Calibration Set Size (α={alpha})', fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'conformal_calibration_sensitivity.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_path}")
    return plot_path


# ─────────────────────────────────────────────────────────────────────────────
# Persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_conformal_config(config, output_path):
    """Save conformal calibration results to JSON."""
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"[OK] Conformal config saved to {output_path}")


def load_conformal_config(config_path):
    """Load conformal calibration results from JSON."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


# ─────────────────────────────────────────────────────────────────────────────
# Main Calibration Pipeline (Phase 1)
# ─────────────────────────────────────────────────────────────────────────────

def run_conformal_calibration(y_true_dict, y_pred_dict, traits, alpha=DEFAULT_ALPHA,
                              model_dir='models'):
    """Run full Phase 1 conformal calibration for all traits.

    Parameters
    ----------
    y_true_dict : dict
        {trait: np.array of true values} on the calibration (validation) set.
    y_pred_dict : dict
        {trait: np.array of predictions} on the calibration (validation) set.
    traits : list
        List of trait names.
    alpha : float
        Miscoverage rate (default 0.10 for 90% coverage).
    model_dir : str
        Directory to save config and plots.

    Returns
    -------
    conformal_config : dict
        Per-trait calibration results.
    """
    plots_dir = os.path.join(model_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    conformal_config = {'alpha': alpha, 'method': 'constant', 'traits': {}}
    width_dict = {}
    all_scores = []

    print("\n" + "=" * 70)
    print(f"CONFORMAL PREDICTION — PHASE 1 (constant width, α={alpha})")
    print("=" * 70)

    print(f"\n{'Trait':<20} {'q̂':>8} {'Mean Width':>12} {'Cal Coverage':>14}")
    print("-" * 58)

    for trait in traits:
        y_true = np.asarray(y_true_dict[trait])
        y_pred = np.asarray(y_pred_dict[trait])

        # Calibrate
        cal_result = calibrate_constant(y_true, y_pred, alpha)
        q_hat = cal_result['q_hat']

        # Compute intervals on calibration set itself (for diagnostics)
        lower, upper = predict_constant_interval(y_pred, q_hat)
        cal_coverage = empirical_coverage(y_true, lower, upper)
        width = mean_interval_width(lower, upper)

        # Store
        conformal_config['traits'][trait] = cal_result
        width_dict[trait] = upper - lower
        all_scores.extend(absolute_residual_score(y_true, y_pred).tolist())

        # Per-trait interval example plot
        plot_intervals_example(y_true, y_pred, lower, upper, trait, plots_dir)

        print(f"{trait:<20} {q_hat:>8.4f} {width:>12.4f} {cal_coverage:>14.4f}")

    # Summary
    q_hats = [conformal_config['traits'][t]['q_hat'] for t in traits]
    print("-" * 58)
    print(f"{'Average':<20} {np.mean(q_hats):>8.4f}")

    # ── Coverage correctness check (pooled scores across traits) ──
    print(f"\n[INFO] Running coverage correctness check (R=1000)...")
    all_scores = np.array(all_scores)
    n_cal = len(y_true_dict[traits[0]])  # per-trait calibration size
    coverages = coverage_correctness_check(all_scores, alpha, n_cal, R=1000)
    if len(coverages) > 0:
        print(f"  Mean coverage across R=1000 splits: {np.mean(coverages):.4f} "
              f"(target: {1 - alpha:.2f})")
        print(f"  Std:  {np.std(coverages):.4f}")
        plot_coverage_histogram(coverages, alpha, n_cal, plots_dir)

    # ── Calibration size sensitivity ──
    print(f"\n[INFO] Running calibration set size sensitivity analysis...")
    sensitivity = calibration_size_sensitivity(all_scores, alpha)
    plot_calibration_size_sensitivity(sensitivity, alpha, plots_dir)

    # ── Interval width distribution plot ──
    plot_interval_widths(width_dict, plots_dir)

    # Save config
    config_path = os.path.join(model_dir, 'conformal_config.json')
    save_conformal_config(conformal_config, config_path)

    return conformal_config


def evaluate_conformal_on_test(y_true_dict, y_pred_dict, traits, conformal_config,
                               model_dir='models'):
    """Evaluate conformal intervals on the held-out test set.

    Parameters
    ----------
    y_true_dict : dict
        {trait: np.array of true values} on the TEST set.
    y_pred_dict : dict
        {trait: np.array of predictions} on the TEST set.
    traits : list
        List of trait names.
    conformal_config : dict
        Output of run_conformal_calibration().
    model_dir : str
        Directory for saving results.

    Returns
    -------
    eval_results : list of dict
        Per-trait evaluation metrics.
    """
    plots_dir = os.path.join(model_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    alpha = conformal_config['alpha']

    print("\n" + "=" * 70)
    print(f"CONFORMAL PREDICTION — TEST SET EVALUATION (α={alpha})")
    print("=" * 70)
    print(f"\n{'Trait':<20} {'q̂':>8} {'Coverage':>10} {'Mean Width':>12} "
          f"{'SSC':>8}")
    print("-" * 62)

    eval_results = []
    for trait in traits:
        y_true = np.asarray(y_true_dict[trait])
        y_pred = np.asarray(y_pred_dict[trait])
        q_hat = conformal_config['traits'][trait]['q_hat']

        lower, upper = predict_constant_interval(y_pred, q_hat)
        coverage = empirical_coverage(y_true, lower, upper)
        width = mean_interval_width(lower, upper)
        ssc = size_stratified_coverage(y_true, lower, upper)

        eval_results.append({
            'trait': trait,
            'method': 'constant',
            'alpha': alpha,
            'q_hat': q_hat,
            'coverage': coverage,
            'mean_width': width,
            'median_width': float(np.median(upper - lower)),
            'ssc': ssc,
        })

        # Per-trait interval plot on test data
        plot_intervals_example(y_true, y_pred, lower, upper, trait, plots_dir,
                               n_show=80)

        print(f"{trait:<20} {q_hat:>8.4f} {coverage:>10.4f} {width:>12.4f} "
              f"{ssc:>8.4f}")

    # Summary
    avg_cov = np.mean([r['coverage'] for r in eval_results])
    avg_width = np.mean([r['mean_width'] for r in eval_results])
    avg_ssc = np.mean([r['ssc'] for r in eval_results])
    print("-" * 62)
    print(f"{'Average':<20} {'':>8} {avg_cov:>10.4f} {avg_width:>12.4f} "
          f"{avg_ssc:>8.4f}")

    target = 1 - alpha
    if abs(avg_cov - target) <= 0.015:
        print(f"\n[OK] Average coverage {avg_cov:.4f} is within ±1.5% of "
              f"target {target:.2f} ✓")
    else:
        print(f"\n[WARN] Average coverage {avg_cov:.4f} deviates from "
              f"target {target:.2f} by {abs(avg_cov - target):.4f}")

    return eval_results
