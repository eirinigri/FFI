"""
CatBoost Training Script for Personality Recognition
Trains 5 separate CatBoost regression models (one per trait).
"""

import os
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kaf10-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.uncertainty.conformal import (
    run_conformal_calibration, evaluate_conformal_on_test,
    run_adaptive_calibration, evaluate_adaptive_on_test,
    get_catboost_virtual_uncertainty, train_residual_model,
    get_residual_model_uncertainty, plot_method_comparison,
    DEFAULT_ALPHA,
)

# Personality traits
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


def concordance_correlation_coefficient(y_true, y_pred):
    """Calculate Concordance Correlation Coefficient (CCC)."""
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    rho = covariance / (std_true * std_pred + 1e-8)
    
    numerator = 2 * rho * std_true * std_pred
    denominator = var_true + var_pred + (mean_true - mean_pred)**2
    
    return numerator / (denominator + 1e-8)


def plot_scatter_ccc(y_true, y_pred, trait_name, ccc, output_dir):
    """Generate scatter plot showing predicted vs actual values with CCC annotation."""
    plt.figure(figsize=(8, 6))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='none', s=20)
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    # Regression line
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    plt.plot(x_line, p(x_line), 'b-', linewidth=2, label=f'Regression (slope={z[0]:.2f})')
    
    plt.xlabel('Actual', fontsize=12)
    plt.ylabel('Predicted', fontsize=12)
    plt.title(f'{trait_name.capitalize()} - CCC: {ccc:.3f}', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save
    plot_path = os.path.join(output_dir, f'scatter_{trait_name}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def plot_correlation_matrix(df, traits, output_dir):
    """Plot correlation matrix between predicted traits."""
    plt.figure(figsize=(10, 8))
    
    # Get target columns
    target_cols = [f'target_{t}' for t in traits]
    corr_matrix = df[target_cols].corr()
    
    # Rename for cleaner labels
    corr_matrix.columns = [t.capitalize() for t in traits]
    corr_matrix.index = [t.capitalize() for t in traits]
    
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
                vmin=-1, vmax=1, square=True, fmt='.2f')
    plt.title('Correlation Matrix Between Personality Traits', fontsize=14)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'correlation_matrix.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def plot_feature_importance(model, feature_names, trait_name, output_dir, top_n=20):
    """Plot top N feature importances for a trait."""
    plt.figure(figsize=(10, 8))
    
    importance = model.get_feature_importance()
    indices = np.argsort(importance)[-top_n:]
    
    plt.barh(range(len(indices)), importance[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Features for {trait_name.capitalize()}')
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f'feature_importance_{trait_name}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path





def plot_residuals(y_true_dict, y_pred_dict, traits, output_dir):
    """Plot residual distributions for all traits."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, trait in enumerate(traits):
        residuals = y_true_dict[trait] - y_pred_dict[trait]
        
        axes[idx].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[idx].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[idx].set_title(f'{trait.capitalize()} (μ={np.mean(residuals):.3f})')
        axes[idx].set_xlabel('Residual (Actual - Predicted)')
        axes[idx].set_ylabel('Frequency')
    
    axes[-1].axis('off')
    plt.suptitle('Residual Distributions', fontsize=14)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'residual_distributions.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def plot_trait_distributions(df, traits, output_dir):
    """Plot box plots for trait score distributions."""
    plt.figure(figsize=(12, 6))
    
    data = [df[f'target_{t}'].values for t in traits]
    labels = [t.capitalize() for t in traits]
    
    bp = plt.boxplot(data, tick_labels=labels, patch_artist=True)
    
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.ylabel('Score')
    plt.title('Personality Trait Score Distributions')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'trait_distributions.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def plot_cv_results(cv_results, output_dir):
    """Plot cross-validation results for each trait."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    traits = list(cv_results.keys())
    
    # CCC per fold
    ax1 = axes[0]
    for trait in traits:
        ax1.plot(range(1, len(cv_results[trait]['ccc']) + 1), cv_results[trait]['ccc'], 
                 marker='o', label=trait.capitalize())
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('CCC')
    ax1.set_title('CCC Across Cross-Validation Folds')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Average metrics bar chart (CCC and RMSE)
    ax2 = axes[1]
    x = np.arange(len(traits))
    width = 0.35
    
    avg_ccc = [np.mean(cv_results[t]['ccc']) for t in traits]
    avg_rmse = [np.mean(cv_results[t]['rmse']) for t in traits]
    
    ax2.bar(x - width/2, avg_ccc, width, label='CCC', color='steelblue')
    ax2.bar(x + width/2, avg_rmse, width, label='RMSE', color='coral')
    ax2.set_ylabel('Score')
    ax2.set_title('Average CV Metrics per Trait')
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.capitalize() for t in traits])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'cv_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def train_catboost_model(X_train, y_train, X_val, y_val, trait_name, model_dir):
    """Train a CatBoost model for a single trait."""
    print(f"\n[INFO] Training model for {trait_name}...")
    
    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function='RMSE',
        early_stopping_rounds=50,
        verbose=100,
        random_seed=42
    )
    
    train_pool = Pool(X_train, y_train)
    val_pool = Pool(X_val, y_val)
    
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    
    # Evaluate
    y_pred = model.predict(X_val)
    
    mae = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    ccc = concordance_correlation_coefficient(y_val, y_pred)
    
    print(f"  MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f} | CCC: {ccc:.4f}")
    
    # Save model
    model_path = os.path.join(model_dir, f'catboost_{trait_name}.cbm')
    model.save_model(model_path)
    print(f"  Saved model to {model_path}")
    
    # Collect learning history
    evals = model.get_evals_result()
    train_rmse = evals['learn']['RMSE']
    val_rmse = evals['validation']['RMSE']
    best_iteration = model.get_best_iteration()
    best_val_rmse = val_rmse[best_iteration]
    
    history_records = []
    for iteration in range(len(train_rmse)):
        history_records.append({
            'trait': trait_name,
            'trait_label': trait_name.capitalize(),
            'iteration': iteration + 1,
            'train_rmse': train_rmse[iteration],
            'validation_rmse': val_rmse[iteration],
            'best_iteration': best_iteration + 1,
            'best_validation_rmse': best_val_rmse
        })
        
    return {
        'trait': trait_name,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'ccc': ccc
    }, history_records


def main():
    parser = argparse.ArgumentParser(description="Train CatBoost models for personality recognition")
    parser.add_argument("--features", type=str, default="data/processed/features.csv", help="Path to extracted features CSV")
    parser.add_argument("--model_dir", type=str, default="models/final_catboost", help="Directory to save trained CatBoost models and conformal configs")
    parser.add_argument("--residual_dir", type=str, default="models/residual_models", help="Directory to save residual uncertainty models")
    parser.add_argument("--results_dir", type=str, default="results/main_models", help="Directory to save reviewer-facing CSV/JSON outputs")
    parser.add_argument("--plots_dir", type=str, default="figures/model_results", help="Directory to save reviewer-facing figures")
    parser.add_argument("--cv_folds", type=int, default=5, help="Number of cross-validation folds (0 to disable)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("CATBOOST PERSONALITY RECOGNITION TRAINING (REGRESSION)")
    print("=" * 70)
    
    # Load features
    print(f"[INFO] Loading features from {args.features}...")
    try:
        if not os.path.exists(args.features):
            raise FileNotFoundError(f"Features file not found: {args.features}")
            
        df = pd.read_csv(args.features)
        
        # Validate required columns
        required_cols = ['split', 'file'] + [f'target_{t}' for t in TRAITS]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in CSV: {missing_cols}")
            
    except Exception as e:
        print(f"[ERROR] Failed to load/validate features: {e}")
        return
    
    # Split into train/val/test
    has_new_splits = 'train' in df['split'].values
    if has_new_splits:
        df_train = df[df['split'] == 'train']
        df_val = df[df['split'] == 'validation']
        df_test = df[df['split'] == 'test'] if 'test' in df['split'].values else None
        df_cal = df[df['split'] == 'cp-calibration']
    else:
        df_train = df[df['split'] == 'training']
        df_val = df[df['split'] == 'validation']
        df_test = df[df['split'] == 'testing'] if 'testing' in df['split'].values else None
        df_cal = df_val
    
    print(f"[INFO] Training samples: {len(df_train)}")
    print(f"[INFO] Validation samples: {len(df_val)}")
    print(f"[INFO] Calibration samples: {len(df_cal)}")
    if df_test is not None:
        print(f"[INFO] Testing samples: {len(df_test)}")
    
    # Get feature columns (exclude metadata and targets)
    feature_cols = [c for c in df.columns if not c.startswith('target_') and c not in ['file', 'split']]
    print(f"[INFO] Using {len(feature_cols)} features")
    
    # Prepare data
    X_train = df_train[feature_cols].values
    X_val = df_val[feature_cols].values
    X_test = df_test[feature_cols].values if df_test is not None else None
    X_cal = df_cal[feature_cols].values
    
    # Create directories
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.residual_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.plots_dir, exist_ok=True)
    plots_dir = args.plots_dir
    
    # =========================================================================
    # CROSS-VALIDATION (if enabled)
    # =========================================================================
    cv_results = {trait: {'ccc': [], 'rmse': []} for trait in TRAITS}
    
    if args.cv_folds > 0:
        print(f"\n{'='*70}")
        print(f"{args.cv_folds}-FOLD CROSS-VALIDATION")
        print("=" * 70)
        
        # Combine train + val for CV
        df_cv = pd.concat([df_train, df_val], ignore_index=True)
        X_cv = df_cv[feature_cols].values
        
        kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_cv), 1):
            print(f"\n--- Fold {fold}/{args.cv_folds} ---")
            
            X_fold_train, X_fold_val = X_cv[train_idx], X_cv[val_idx]
            
            for trait in TRAITS:
                y_all = df_cv[f'target_{trait}'].values
                y_fold_train, y_fold_val = y_all[train_idx], y_all[val_idx]
                
                model = CatBoostRegressor(
                    iterations=500,
                    learning_rate=0.05,
                    depth=6,
                    loss_function='RMSE',
                    early_stopping_rounds=30,
                    verbose=0,
                    random_seed=42
                )
                
                model.fit(Pool(X_fold_train, y_fold_train), 
                         eval_set=Pool(X_fold_val, y_fold_val), 
                         use_best_model=True)
                
                y_pred = model.predict(X_fold_val)
                
                ccc = concordance_correlation_coefficient(y_fold_val, y_pred)
                rmse = np.sqrt(mean_squared_error(y_fold_val, y_pred))
                
                cv_results[trait]['ccc'].append(ccc)
                cv_results[trait]['rmse'].append(rmse)
            
            print(f"  Fold {fold} complete")
        
        # CV Summary
        print(f"\n{'='*70}")
        print("CROSS-VALIDATION SUMMARY")
        print("=" * 70)
        print(f"{'Trait':<20} {'Avg CCC':>10} {'Std CCC':>10} {'Avg RMSE':>10}")
        print("-" * 60)
        for trait in TRAITS:
            avg_ccc = np.mean(cv_results[trait]['ccc'])
            std_ccc = np.std(cv_results[trait]['ccc'])
            avg_rmse = np.mean(cv_results[trait]['rmse'])
            print(f"{trait:<20} {avg_ccc:>10.4f} {std_ccc:>10.4f} {avg_rmse:>10.4f}")
        
        # Plot CV results
        plot_cv_results(cv_results, plots_dir)
        print(f"\n  Saved: {plots_dir}/cv_results.png")
    
    # =========================================================================
    # FINAL MODEL TRAINING
    # =========================================================================
    print(f"\n{'='*70}")
    print("TRAINING FINAL MODELS")
    print("=" * 70)
    
    results = []
    all_history = []
    models = {}
    y_true_dict = {}
    y_pred_dict = {}
    y_true_cal_dict = {}
    y_pred_cal_dict = {}
    
    for trait in TRAITS:
        y_train = df_train[f'target_{trait}'].values
        y_val = df_val[f'target_{trait}'].values
        y_cal = df_cal[f'target_{trait}'].values
        
        result, history_records = train_catboost_model(X_train, y_train, X_val, y_val, trait, args.model_dir)
        results.append(result)
        all_history.extend(history_records)
        
        # Load model for later evaluation
        model = CatBoostRegressor()
        model.load_model(os.path.join(args.model_dir, f'catboost_{trait}.cbm'))
        models[trait] = model
        
        # Store predictions for plots
        y_true_dict[trait] = y_val
        y_pred_dict[trait] = model.predict(X_val)
        
        # Store predictions for conformal calibration
        y_true_cal_dict[trait] = y_cal
        y_pred_cal_dict[trait] = model.predict(X_cal)
    
    # Regression Summary
    print("\n" + "=" * 70)
    print("REGRESSION METRICS (Validation Set)")
    print("=" * 70)
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print(f"\n[SUMMARY] Average CCC: {results_df['ccc'].mean():.4f}")
    
    # Save learning history
    history_df = pd.DataFrame(all_history)
    history_path = os.path.join(args.results_dir, 'catboost_learning_history.csv')
    history_df.to_csv(history_path, index=False)
    print(f"[OK] Learning history saved to {history_path}")

    # =========================================================================
    # CONFORMAL PREDICTION — PHASE 1 (constant-width intervals)
    # =========================================================================
    # Calibrate on calibration set (= cp-calibration split if present, else validation set)
    conformal_config = run_conformal_calibration(
        y_true_cal_dict, y_pred_cal_dict, TRAITS,
        alpha=DEFAULT_ALPHA, model_dir=args.model_dir
    )

    # Evaluate on test set if available
    if df_test is not None:
        y_true_test = {}
        y_pred_test = {}
        for trait in TRAITS:
            y_true_test[trait] = df_test[f'target_{trait}'].values
            y_pred_test[trait] = models[trait].predict(X_test)

        eval_results = evaluate_conformal_on_test(
            y_true_test, y_pred_test, TRAITS,
            conformal_config, model_dir=args.model_dir
        )

        # Save evaluation results
        eval_df = pd.DataFrame(eval_results)
        eval_path = os.path.join(args.results_dir, 'conformal_evaluation.csv')
        eval_df.to_csv(eval_path, index=False)
        print(f"[OK] Conformal evaluation saved to {eval_path}")

    # =========================================================================
    # CONFORMAL PREDICTION — PHASE 2 (adaptive-width intervals)
    # =========================================================================
    # Option A: Virtual-ensemble uncertainty (zero extra training)
    print("\n[INFO] Computing virtual-ensemble uncertainty estimates...")
    unc_cal_ve = {}
    unc_test_ve = {}
    for trait in TRAITS:
        unc_cal_ve[trait] = get_catboost_virtual_uncertainty(models[trait], X_cal)
        if X_test is not None:
            unc_test_ve[trait] = get_catboost_virtual_uncertainty(
                models[trait], X_test
            )

    # Option B: Learned residual model uncertainty
    print("[INFO] Training residual models for learned uncertainty...")
    residual_models = {}
    unc_cal_res = {}
    unc_test_res = {}
    for trait in TRAITS:
        y_train_trait = df_train[f'target_{trait}'].values
        y_pred_train_trait = models[trait].predict(X_train)
        res_model = train_residual_model(
            X_train, y_train_trait, y_pred_train_trait,
            X_val, y_true_dict[trait], y_pred_dict[trait],
            trait, args.residual_dir
        )
        residual_models[trait] = res_model
        unc_cal_res[trait] = get_residual_model_uncertainty(res_model, X_cal)
        if X_test is not None:
            unc_test_res[trait] = get_residual_model_uncertainty(
                res_model, X_test
            )

    # Pick the better uncertainty source: try both, compare on validation/calibration set
    # We calibrate with both and keep the one that yields narrower intervals
    # while maintaining coverage.
    from src.uncertainty.conformal import calibrate_adaptive, predict_adaptive_interval
    from src.uncertainty.conformal import empirical_coverage, mean_interval_width

    print("\n[INFO] Selecting best uncertainty source per trait...")
    best_unc_cal = {}
    best_unc_test = {}
    best_source = {}
    for trait in TRAITS:
        y_t = np.asarray(y_true_cal_dict[trait])
        y_p = np.asarray(y_pred_cal_dict[trait])

        # Virtual-ensemble variant
        cal_ve = calibrate_adaptive(y_t, y_p, unc_cal_ve[trait], DEFAULT_ALPHA)
        lo_ve, hi_ve = predict_adaptive_interval(
            y_p, cal_ve['q_hat'], unc_cal_ve[trait]
        )
        w_ve = mean_interval_width(lo_ve, hi_ve)
        c_ve = empirical_coverage(y_t, lo_ve, hi_ve)

        # Residual-model variant
        cal_res = calibrate_adaptive(y_t, y_p, unc_cal_res[trait], DEFAULT_ALPHA)
        lo_res, hi_res = predict_adaptive_interval(
            y_p, cal_res['q_hat'], unc_cal_res[trait]
        )
        w_res = mean_interval_width(lo_res, hi_res)
        c_res = empirical_coverage(y_t, lo_res, hi_res)

        # Prefer the narrower one (both guarantee marginal coverage by design)
        if w_res <= w_ve:
            best_unc_cal[trait] = unc_cal_res[trait]
            best_unc_test[trait] = unc_test_res.get(trait)
            best_source[trait] = 'residual'
        else:
            best_unc_cal[trait] = unc_cal_ve[trait]
            best_unc_test[trait] = unc_test_ve.get(trait)
            best_source[trait] = 'virtual_ensemble'

        print(f"  {trait}: VE width={w_ve:.4f} cov={c_ve:.4f} | "
              f"Residual width={w_res:.4f} cov={c_res:.4f} → {best_source[trait]}")

    # Run adaptive calibration with the selected uncertainty
    adaptive_config = run_adaptive_calibration(
        y_true_cal_dict, y_pred_cal_dict, best_unc_cal, TRAITS,
        alpha=DEFAULT_ALPHA, model_dir=args.model_dir
    )

    # Evaluate adaptive on test set
    adaptive_eval_results = []
    if df_test is not None and all(v is not None for v in best_unc_test.values()):
        adaptive_eval_results = evaluate_adaptive_on_test(
            y_true_test, y_pred_test, best_unc_test, TRAITS,
            adaptive_config, model_dir=args.model_dir
        )

        # Merge Phase 1 + Phase 2 evaluation results and save
        all_eval = eval_results + adaptive_eval_results
        all_eval_df = pd.DataFrame(all_eval)
        eval_path = os.path.join(args.results_dir, 'conformal_evaluation.csv')
        all_eval_df.to_csv(eval_path, index=False)
        print(f"[OK] Combined conformal evaluation saved to {eval_path}")

        # Method comparison plot
        comparison_data = {}
        for trait in TRAITS:
            const_row = [r for r in eval_results if r['trait'] == trait][0]
            adapt_row = [r for r in adaptive_eval_results
                         if r['trait'] == trait][0]
            comparison_data[trait] = {
                'constant': const_row,
                'adaptive': adapt_row,
            }
        plot_method_comparison(comparison_data, plots_dir)

    # =========================================================================
    # GENERATE ALL VISUALIZATIONS
    # =========================================================================
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    
    # 1. Scatter plots (CCC)
    print("\n[1/6] Scatter Plots (Predicted vs Actual)...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, trait in enumerate(TRAITS):
        y_true = y_true_dict[trait]
        y_pred = y_pred_dict[trait]
        ccc = concordance_correlation_coefficient(y_true, y_pred)
        
        plot_scatter_ccc(y_true, y_pred, trait, ccc, plots_dir)
        
        ax = axes[idx]
        ax.scatter(y_true, y_pred, alpha=0.5, s=15)
        min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{trait.capitalize()} (CCC: {ccc:.3f})')
        ax.grid(True, alpha=0.3)
    
    axes[-1].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'scatter_all_traits.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: scatter_all_traits.png and individual scatter plots")
    
    # 2. Correlation Matrix
    print("[2/6] Correlation Matrix...")
    plot_correlation_matrix(df, TRAITS, plots_dir)
    print("  Saved: correlation_matrix.png")
    
    # 3. Feature Importance
    print("[3/6] Feature Importance (Top 20 per trait)...")
    for trait in TRAITS:
        plot_feature_importance(models[trait], feature_cols, trait, plots_dir)
    print("  Saved: feature_importance_*.png")
    

    
    # 5. Residual Distributions
    print("[4/5] Residual Distributions...")
    plot_residuals(y_true_dict, y_pred_dict, TRAITS, plots_dir)
    print("  Saved: residual_distributions.png")
    
    # 6. Trait Distribution Box Plots
    print("[5/5] Trait Score Distributions...")
    plot_trait_distributions(df, TRAITS, plots_dir)
    print("  Saved: trait_distributions.png")
    
    # Save results
    results_path = os.path.join(args.results_dir, 'training_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n[OK] Results saved to {results_path}")
    print(f"[OK] All plots saved to {plots_dir}/")


if __name__ == "__main__":
    main()
