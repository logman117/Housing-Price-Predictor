"""
Housing Price Predictor - Main Pipeline
Regression with XGBoost GPU acceleration and SHAP interpretability.

Target Metrics:
- RMSE < $25,000
- R-squared > 0.90
- MAE < $15,000
"""

import os
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import (
    load_train_data, load_test_data, validate_data,
    split_data, get_missing_percentages
)
from preprocessing import (
    preprocess_data, get_feature_matrix,
    preprocess_train, preprocess_test
)
from model import (
    HousingRegressor, cross_validate_model,
    create_stacking_regressor, blend_predictions
)
from evaluation import (
    evaluate_predictions, check_overfitting, check_cv_variance,
    get_residual_stats, calculate_kaggle_score, compare_models,
    get_prediction_vs_actual_data, get_residual_plot_data
)
from optimization import HousingOptimizer, compare_model_types
from interpretability import (
    get_shap_feature_importance, get_top_features,
    get_summary_plot_data, calculate_shap_values
)

warnings.filterwarnings('ignore')

# Configuration
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Optimization trials (can be set via env variable)
N_TRIALS = int(os.environ.get('OPTUNA_TRIALS', 50))


def plot_model_comparison(results: dict, save_path: Path):
    """Plot model comparison bar chart."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    models = list(results.keys())
    metrics = ['rmse', 'mae', 'r2']
    titles = ['RMSE (lower is better)', 'MAE (lower is better)', 'R² (higher is better)']

    for ax, metric, title in zip(axes, metrics, titles):
        values = [results[m][metric] for m in models]

        bars = ax.bar(models, values, color=['#3498db', '#e74c3c', '#2ecc71', '#9b59b6'][:len(models)])
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel(metric.upper())

        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:,.0f}' if metric != 'r2' else f'{val:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_prediction_vs_actual(y_true, y_pred, save_path: Path):
    """Plot predicted vs actual values."""
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(y_true, y_pred, alpha=0.5, s=20, c='#3498db')

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

    ax.set_xlabel('Actual Price ($)', fontsize=12)
    ax.set_ylabel('Predicted Price ($)', fontsize=12)
    ax.set_title('Predicted vs Actual House Prices', fontsize=14, fontweight='bold')
    ax.legend()

    # Format axes
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_residuals(y_true, y_pred, save_path: Path):
    """Plot residual analysis."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5, s=20, c='#3498db')
    axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0].set_xlabel('Predicted Price ($)', fontsize=12)
    axes[0].set_ylabel('Residual ($)', fontsize=12)
    axes[0].set_title('Residuals vs Predicted Values', fontsize=12, fontweight='bold')
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

    # Residual distribution
    axes[1].hist(residuals, bins=50, color='#3498db', edgecolor='white', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Residual ($)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Residual Distribution', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_importance(importance: dict, save_path: Path, top_n: int = 20):
    """Plot SHAP feature importance."""
    # Sort and get top N
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features = [f[0] for f in sorted_importance]
    values = [f[1] for f in sorted_importance]

    fig, ax = plt.subplots(figsize=(10, 8))

    bars = ax.barh(range(len(features)), values, color='#3498db')
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importance (SHAP)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_optimization_history(optimizer: HousingOptimizer, save_path: Path):
    """Plot Bayesian optimization history."""
    plot_data = optimizer.get_optimization_plot_data()

    if not plot_data:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(plot_data['trials'], plot_data['values'], 'o-', alpha=0.5, label='Trial Value')
    ax.plot(plot_data['trials'], plot_data['best_values'], 'r-', lw=2, label='Best Value')

    ax.set_xlabel('Trial', fontsize=12)
    ax.set_ylabel('RMSE', fontsize=12)
    ax.set_title('Bayesian Optimization History', fontsize=14, fontweight='bold')
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_shap_summary(model, X, save_path: Path):
    """Plot SHAP summary plot."""
    import shap

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=20)
        plt.title('SHAP Summary Plot', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")
    except Exception as e:
        print(f"  Warning: Could not create SHAP summary plot: {e}")


def main():
    """Main pipeline execution."""
    print("=" * 60)
    print("HOUSING PRICE PREDICTOR")
    print("XGBoost + SHAP + Bayesian Optimization")
    print("=" * 60)

    # 1. Load Data
    print("\n[1/8] Loading data...")
    train_df = load_train_data()
    test_df = load_test_data()
    print(f"  Training samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")

    # Check missing values
    missing = get_missing_percentages(train_df)
    high_missing = [col for col, pct in missing.items() if pct > 50]
    print(f"  Columns with >50% missing: {len(high_missing)}")

    # 2. Preprocess Data
    print("\n[2/8] Preprocessing data...")
    train_processed, preprocessor = preprocess_train(train_df)
    test_processed = preprocess_test(test_df, preprocessor)

    # Extract features and target
    X, y = get_feature_matrix(train_processed, target_col='SalePrice')
    X_test = test_processed.drop('SalePrice', axis=1, errors='ignore')

    # Ensure test has same columns as train
    for col in X.columns:
        if col not in X_test.columns:
            X_test[col] = 0
    X_test = X_test[X.columns]

    print(f"  Features after preprocessing: {X.shape[1]}")
    print(f"  Target range: ${y.min():,.0f} - ${y.max():,.0f}")

    # Log transform target (standard for Kaggle housing competition)
    y_log = np.log1p(y)

    # Split data
    X_train, X_val, y_train_log, y_val_log = split_data(X, y_log, test_size=0.2, random_state=42)
    y_train = np.expm1(y_train_log)
    y_val = np.expm1(y_val_log)
    print(f"  Training set: {len(X_train)}, Validation set: {len(X_val)}")

    # 3. Compare Base Models
    print("\n[3/8] Training base models...")
    model_types = ['xgboost', 'lightgbm', 'ridge', 'random_forest']
    model_results = {}

    for model_type in model_types:
        print(f"  Training {model_type}...")
        model = HousingRegressor(model_type=model_type)
        model.fit(X_train, y_train_log)  # Train on log-transformed target

        # Evaluate - transform predictions back
        train_pred_log = model.predict(X_train)
        val_pred_log = model.predict(X_val)
        train_pred = np.expm1(train_pred_log)
        val_pred = np.expm1(val_pred_log)

        train_metrics = evaluate_predictions(y_train, train_pred)
        val_metrics = evaluate_predictions(y_val, val_pred)

        model_results[model_type] = val_metrics
        print(f"    Val RMSE: ${val_metrics['rmse']:,.0f}, R²: {val_metrics['r2']:.4f}")

    # 4. Bayesian Optimization (on log-transformed target)
    print(f"\n[4/8] Bayesian optimization ({N_TRIALS} trials)...")
    optimizer = HousingOptimizer(model_type='xgboost')
    best_params = optimizer.optimize(X_train, y_train_log, n_trials=N_TRIALS, cv=5)
    print(f"  Best RMSE from CV: ${optimizer.study.best_value:,.0f}")
    print(f"  Best params: {best_params}")

    # 5. Train Final Model - Use ensemble with Ridge as primary (best performer)
    print("\n[5/8] Training ensemble model...")

    # Ridge performed best - use it with higher weight
    ridge_model = HousingRegressor(model_type='ridge', alpha=1.0)
    ridge_model.fit(X_train, y_train_log)

    # XGBoost for diversity
    final_params = best_params.copy()
    final_params['reg_alpha'] = max(final_params.get('reg_alpha', 0.1), 0.5)
    final_params['reg_lambda'] = max(final_params.get('reg_lambda', 1.0), 1.0)
    final_params['n_estimators'] = min(final_params.get('n_estimators', 500), 800)

    xgb_model = HousingRegressor(model_type='xgboost', **final_params)
    xgb_model.fit(X_train, y_train_log, eval_set=[(X_val, y_val_log)])

    lgb_model = HousingRegressor(model_type='lightgbm', n_estimators=500, max_depth=6,
                                  num_leaves=31, reg_alpha=0.5, reg_lambda=1.0)
    lgb_model.fit(X_train, y_train_log)

    # Blend predictions - Ridge performs best so give it higher weight
    ridge_pred_val_log = ridge_model.predict(X_val)
    xgb_pred_val_log = xgb_model.predict(X_val)
    lgb_pred_val_log = lgb_model.predict(X_val)

    # Ridge: 50%, XGBoost: 35%, LightGBM: 15%
    val_pred_log = blend_predictions([ridge_pred_val_log, xgb_pred_val_log, lgb_pred_val_log],
                                  weights=[0.50, 0.35, 0.15])
    val_pred = np.expm1(val_pred_log)

    ridge_pred_train_log = ridge_model.predict(X_train)
    xgb_pred_train_log = xgb_model.predict(X_train)
    lgb_pred_train_log = lgb_model.predict(X_train)
    train_pred_log = blend_predictions([ridge_pred_train_log, xgb_pred_train_log, lgb_pred_train_log],
                                    weights=[0.50, 0.35, 0.15])
    train_pred = np.expm1(train_pred_log)

    # Use xgb_model as final_model for SHAP analysis
    final_model = xgb_model

    train_metrics = evaluate_predictions(y_train, train_pred)
    val_metrics = evaluate_predictions(y_val, val_pred)
    model_results['xgboost_optimized'] = val_metrics

    print(f"  Optimized Val RMSE: ${val_metrics['rmse']:,.0f}")
    print(f"  Optimized Val R²: {val_metrics['r2']:.4f}")
    print(f"  Optimized Val MAE: ${val_metrics['mae']:,.0f}")

    # 6. Overfitting Check
    print("\n[6/8] Checking for overfitting...")
    overfit_result = check_overfitting(train_metrics['rmse'], val_metrics['rmse'])
    print(f"  Train RMSE: ${train_metrics['rmse']:,.0f}")
    print(f"  Val RMSE: ${val_metrics['rmse']:,.0f}")
    print(f"  Gap: {overfit_result['gap']*100:.1f}%")
    print(f"  Is Overfit: {overfit_result['is_overfit']}")

    # Cross-validation (using log-transformed target)
    cv_scores = cross_validate_model(final_model, X, y_log, cv=5)
    cv_result = check_cv_variance(cv_scores['rmse'])
    print(f"  CV RMSE: ${cv_result['mean']:,.0f} (+/- ${cv_result['std']:,.0f})")
    print(f"  CV Stable: {cv_result['is_stable']}")

    # 7. SHAP Interpretability
    print("\n[7/8] Computing SHAP values...")
    shap_importance = get_shap_feature_importance(final_model.model, X_val)
    top_features = get_top_features(final_model.model, X_val, n=10)
    print(f"  Top features: {', '.join(top_features[:5])}...")

    # 8. Generate Visualizations
    print("\n[8/8] Generating visualizations...")
    plot_model_comparison(model_results, RESULTS_DIR / "model_comparison.png")
    plot_prediction_vs_actual(y_val, val_pred, RESULTS_DIR / "prediction_vs_actual.png")
    plot_residuals(y_val, val_pred, RESULTS_DIR / "residuals.png")
    plot_feature_importance(shap_importance, RESULTS_DIR / "feature_importance.png")
    plot_optimization_history(optimizer, RESULTS_DIR / "optimization_history.png")
    plot_shap_summary(final_model.model, X_val, RESULTS_DIR / "shap_summary.png")

    # Generate Kaggle submission using ensemble (transform back from log)
    print("\n[FINAL] Generating Kaggle submission...")
    ridge_test_log = ridge_model.predict(X_test)
    xgb_test_log = xgb_model.predict(X_test)
    lgb_test_log = lgb_model.predict(X_test)
    test_pred_log = blend_predictions([ridge_test_log, xgb_test_log, lgb_test_log],
                                          weights=[0.50, 0.35, 0.15])
    test_predictions = np.expm1(test_pred_log)
    submission = pd.DataFrame({
        'Id': test_df['Id'],
        'SalePrice': test_predictions
    })
    submission.to_csv(RESULTS_DIR / "submission.csv", index=False)
    print(f"  Saved: {RESULTS_DIR / 'submission.csv'}")

    # Save results summary
    def convert_to_json_serializable(obj):
        """Convert numpy types to Python native types."""
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results_summary = {
        'validation_metrics': {
            'rmse': float(val_metrics['rmse']),
            'mae': float(val_metrics['mae']),
            'r2': float(val_metrics['r2']),
            'mape': float(val_metrics['mape'])
        },
        'cv_metrics': {
            'rmse_mean': float(cv_result['mean']),
            'rmse_std': float(cv_result['std']),
            'is_stable': bool(cv_result['is_stable'])
        },
        'overfitting_check': {
            'train_rmse': float(train_metrics['rmse']),
            'val_rmse': float(val_metrics['rmse']),
            'gap': float(overfit_result['gap']),
            'is_overfit': bool(overfit_result['is_overfit'])
        },
        'best_params': {k: convert_to_json_serializable(v) for k, v in best_params.items()},
        'top_features': top_features,
        'targets_met': {
            'rmse_under_25k': bool(val_metrics['rmse'] < 25000),
            'r2_over_090': bool(val_metrics['r2'] > 0.90),
            'mae_under_15k': bool(val_metrics['mae'] < 15000)
        }
    }

    with open(RESULTS_DIR / "results.json", 'w') as f:
        json.dump(results_summary, f, indent=2)
    print(f"  Saved: {RESULTS_DIR / 'results.json'}")

    # Final Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Validation RMSE: ${val_metrics['rmse']:,.0f} (target: <$25,000)")
    print(f"Validation R²: {val_metrics['r2']:.4f} (target: >0.90)")
    print(f"Validation MAE: ${val_metrics['mae']:,.0f} (target: <$15,000)")
    print(f"CV RMSE: ${cv_result['mean']:,.0f} (+/- ${cv_result['std']:,.0f})")
    print("-" * 60)

    # Check targets
    targets = results_summary['targets_met']
    all_met = all(targets.values())
    print(f"RMSE < $25,000: {'PASS' if targets['rmse_under_25k'] else 'FAIL'}")
    print(f"R² > 0.90: {'PASS' if targets['r2_over_090'] else 'FAIL'}")
    print(f"MAE < $15,000: {'PASS' if targets['mae_under_15k'] else 'FAIL'}")
    print("-" * 60)
    print(f"ALL TARGETS MET: {'YES' if all_met else 'NO'}")
    print("=" * 60)

    return results_summary


if __name__ == "__main__":
    results = main()
