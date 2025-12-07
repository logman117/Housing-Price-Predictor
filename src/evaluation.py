"""
Evaluation Module - Housing Price Predictor
Comprehensive metrics, overfitting detection, and analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_squared_log_error
)
from scipy import stats


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        RMSE value.
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        MAE value.
    """
    return mean_absolute_error(y_true, y_pred)


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R-squared (coefficient of determination).

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        R² value.
    """
    return r2_score(y_true, y_pred)


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Percentage Error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        MAPE value as percentage.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Log Error (Kaggle metric).

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        RMSLE value.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Ensure non-negative
    y_pred = np.maximum(y_pred, 0)

    return np.sqrt(mean_squared_log_error(y_true, y_pred))


def evaluate_predictions(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, float]:
    """
    Calculate all evaluation metrics.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary with all metric values.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        'rmse': calculate_rmse(y_true, y_pred),
        'mae': calculate_mae(y_true, y_pred),
        'r2': calculate_r2(y_true, y_pred),
        'mape': calculate_mape(y_true, y_pred),
        'rmsle': calculate_rmsle(y_true, y_pred)
    }


def check_overfitting(
    train_score: float,
    test_score: float,
    threshold: float = 0.15
) -> Dict:
    """
    Check for overfitting based on train/test gap.

    Args:
        train_score: Training RMSE.
        test_score: Test/validation RMSE.
        threshold: Maximum acceptable gap (as ratio).

    Returns:
        Dictionary with overfitting analysis.
    """
    gap = (test_score - train_score) / train_score if train_score > 0 else 0

    return {
        'is_overfit': gap > threshold,
        'gap': gap,
        'train_score': train_score,
        'test_score': test_score,
        'threshold': threshold
    }


def check_cv_variance(
    cv_scores: np.ndarray,
    threshold: float = 5000
) -> Dict:
    """
    Check cross-validation score stability.

    Args:
        cv_scores: Array of CV scores.
        threshold: Maximum acceptable standard deviation.

    Returns:
        Dictionary with stability analysis.
    """
    std = np.std(cv_scores)
    mean = np.mean(cv_scores)

    return {
        'is_stable': std < threshold,
        'std': std,
        'mean': mean,
        'cv': std / mean if mean > 0 else 0,  # Coefficient of variation
        'min': np.min(cv_scores),
        'max': np.max(cv_scores)
    }


def calculate_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> np.ndarray:
    """
    Calculate prediction residuals.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Array of residuals (true - predicted).
    """
    return np.array(y_true) - np.array(y_pred)


def get_residual_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate residual statistics.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary with residual statistics.
    """
    residuals = calculate_residuals(y_true, y_pred)

    return {
        'mean': np.mean(residuals),
        'std': np.std(residuals),
        'median': np.median(residuals),
        'min': np.min(residuals),
        'max': np.max(residuals),
        'skew': stats.skew(residuals),
        'kurtosis': stats.kurtosis(residuals)
    }


def check_residual_normality(
    residuals: np.ndarray,
    alpha: float = 0.05
) -> Dict:
    """
    Check if residuals are normally distributed.

    Args:
        residuals: Array of residuals.
        alpha: Significance level.

    Returns:
        Dictionary with normality test results.
    """
    # Shapiro-Wilk test (works well for n < 5000)
    if len(residuals) < 5000:
        stat, p_value = stats.shapiro(residuals[:min(len(residuals), 5000)])
    else:
        # Use D'Agostino-Pearson for larger samples
        stat, p_value = stats.normaltest(residuals)

    return {
        'is_normal': p_value > alpha,
        'p_value': p_value,
        'statistic': stat
    }


def check_heteroscedasticity(
    y_pred: np.ndarray,
    residuals: np.ndarray
) -> Dict:
    """
    Check for heteroscedasticity in residuals.

    Args:
        y_pred: Predicted values.
        residuals: Residual values.

    Returns:
        Dictionary with heteroscedasticity analysis.
    """
    # Simple correlation between |residuals| and predictions
    abs_residuals = np.abs(residuals)
    correlation, p_value = stats.pearsonr(y_pred, abs_residuals)

    return {
        'has_heteroscedasticity': abs(correlation) > 0.3,
        'correlation': correlation,
        'p_value': p_value
    }


def evaluate_by_price_range(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ranges: List[Tuple[float, float]]
) -> List[Dict]:
    """
    Evaluate metrics by price range.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        ranges: List of (min, max) tuples defining ranges.

    Returns:
        List of metric dictionaries per range.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    results = []

    for low, high in ranges:
        mask = (y_true >= low) & (y_true < high)

        if mask.sum() > 0:
            metrics = evaluate_predictions(y_true[mask], y_pred[mask])
            metrics['range'] = (low, high)
            metrics['count'] = int(mask.sum())
            results.append(metrics)
        else:
            results.append({
                'range': (low, high),
                'count': 0,
                'rmse': np.nan,
                'mae': np.nan,
                'r2': np.nan,
                'mape': np.nan
            })

    return results


def identify_problematic_ranges(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ranges: List[Tuple[float, float]]
) -> List[Dict]:
    """
    Identify price ranges with high prediction error.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        ranges: List of (min, max) tuples.

    Returns:
        List of metrics per range, sorted by error.
    """
    return evaluate_by_price_range(y_true, y_pred, ranges)


def calculate_kaggle_score(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    Calculate Kaggle competition score (RMSLE).

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        RMSLE score.
    """
    return calculate_rmsle(y_true, y_pred)


def compare_models(
    model_results: Dict[str, Dict],
    metric: str = 'rmse'
) -> List[Tuple[str, float]]:
    """
    Compare and rank multiple models.

    Args:
        model_results: Dictionary of model name -> metrics dict.
        metric: Metric to rank by.

    Returns:
        List of (model_name, score) tuples, sorted best to worst.
    """
    scores = [(name, results[metric]) for name, results in model_results.items()]

    # Lower is better for error metrics
    reverse = metric in ['r2']  # Only R² is higher-is-better

    return sorted(scores, key=lambda x: x[1], reverse=reverse)


def get_best_model(
    model_results: Dict[str, Dict],
    metric: str = 'rmse'
) -> str:
    """
    Get the name of the best performing model.

    Args:
        model_results: Dictionary of model name -> metrics dict.
        metric: Metric to evaluate by.

    Returns:
        Name of best model.
    """
    ranking = compare_models(model_results, metric)
    return ranking[0][0]


def get_prediction_vs_actual_data(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict:
    """
    Prepare data for prediction vs actual plot.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary with plot data.
    """
    return {
        'actual': np.array(y_true),
        'predicted': np.array(y_pred)
    }


def get_residual_plot_data(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict:
    """
    Prepare data for residual plot.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary with plot data.
    """
    residuals = calculate_residuals(y_true, y_pred)

    return {
        'predicted': np.array(y_pred),
        'residuals': residuals
    }


def get_learning_curve_data(
    train_sizes: List[int],
    train_scores: List[float],
    test_scores: List[float]
) -> Dict:
    """
    Prepare data for learning curve plot.

    Args:
        train_sizes: Sample sizes used.
        train_scores: Training scores at each size.
        test_scores: Test scores at each size.

    Returns:
        Dictionary with plot data.
    """
    train_scores = np.array(train_scores)
    test_scores = np.array(test_scores)

    return {
        'train_sizes': train_sizes,
        'train_scores': train_scores,
        'test_scores': test_scores,
        'gap': train_scores - test_scores
    }


def generate_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_pred: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None
) -> Dict:
    """
    Generate comprehensive evaluation report.

    Args:
        y_true: Test/validation true values.
        y_pred: Test/validation predictions.
        train_pred: Optional training predictions.
        y_train: Optional training true values.

    Returns:
        Complete evaluation report dictionary.
    """
    report = {
        'test_metrics': evaluate_predictions(y_true, y_pred),
        'residual_stats': get_residual_stats(y_true, y_pred)
    }

    if train_pred is not None and y_train is not None:
        train_metrics = evaluate_predictions(y_train, train_pred)
        report['train_metrics'] = train_metrics
        report['overfitting'] = check_overfitting(
            train_metrics['rmse'],
            report['test_metrics']['rmse']
        )

    return report
