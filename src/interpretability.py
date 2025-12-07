"""
Interpretability Module - Housing Price Predictor
SHAP-based model interpretability and feature analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
import shap


def create_shap_explainer(
    model: Any,
    X: pd.DataFrame,
    explainer_type: str = 'auto'
) -> shap.Explainer:
    """
    Create SHAP explainer for a model.

    Args:
        model: Fitted model (XGBoost, LightGBM, etc.).
        X: Feature DataFrame for background data.
        explainer_type: Type of explainer ('tree', 'kernel', 'auto').

    Returns:
        SHAP Explainer object.
    """
    if explainer_type == 'auto':
        # Try TreeExplainer first (faster for tree models)
        try:
            return shap.TreeExplainer(model)
        except Exception:
            # Fall back to Explainer (auto-detects best method)
            return shap.Explainer(model, X)
    elif explainer_type == 'tree':
        return shap.TreeExplainer(model)
    else:
        return shap.KernelExplainer(model.predict, shap.sample(X, 100))


def calculate_shap_values(
    model: Any,
    X: pd.DataFrame,
    explainer: Optional[shap.Explainer] = None
) -> np.ndarray:
    """
    Calculate SHAP values for predictions.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        explainer: Optional pre-created explainer.

    Returns:
        Array of SHAP values with shape (n_samples, n_features).
    """
    if explainer is None:
        explainer = create_shap_explainer(model, X)

    shap_values = explainer.shap_values(X)

    # Handle different return types
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    return shap_values


def get_shap_base_value(model: Any, X: pd.DataFrame) -> float:
    """
    Get the base value (expected value) from SHAP explainer.

    Args:
        model: Fitted model.
        X: Feature DataFrame.

    Returns:
        Base value for predictions.
    """
    explainer = create_shap_explainer(model, X)

    if hasattr(explainer, 'expected_value'):
        base_value = explainer.expected_value
        if isinstance(base_value, np.ndarray):
            return float(base_value[0]) if len(base_value) > 0 else float(base_value)
        return float(base_value)

    return float(X.mean().mean())


def get_shap_feature_importance(
    model: Any,
    X: pd.DataFrame
) -> Dict[str, float]:
    """
    Get global feature importance from SHAP values.

    Args:
        model: Fitted model.
        X: Feature DataFrame.

    Returns:
        Dictionary mapping feature names to importance values.
    """
    shap_values = calculate_shap_values(model, X)

    # Mean absolute SHAP value per feature
    importance = np.abs(shap_values).mean(axis=0)

    return dict(zip(X.columns, importance))


def get_top_features(
    model: Any,
    X: pd.DataFrame,
    n: int = 10
) -> List[str]:
    """
    Get top N most important features.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        n: Number of top features.

    Returns:
        List of top feature names.
    """
    importance = get_shap_feature_importance(model, X)
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)

    return [f[0] for f in sorted_features[:n]]


def compare_importance_methods(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series
) -> Dict[str, Dict[str, float]]:
    """
    Compare different feature importance methods.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        y: Target Series.

    Returns:
        Dictionary with importance from each method.
    """
    results = {}

    # SHAP importance
    results['shap'] = get_shap_feature_importance(model, X)

    # Native feature importance (if available)
    if hasattr(model, 'feature_importances_'):
        results['native'] = dict(zip(X.columns, model.feature_importances_))

    return results


def explain_prediction(
    model: Any,
    X_background: pd.DataFrame,
    X_instance: pd.DataFrame
) -> Dict:
    """
    Explain a single prediction.

    Args:
        model: Fitted model.
        X_background: Background data for explainer.
        X_instance: Single instance to explain.

    Returns:
        Dictionary with prediction explanation.
    """
    explainer = create_shap_explainer(model, X_background)
    shap_values = explainer.shap_values(X_instance)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    base_value = get_shap_base_value(model, X_background)
    prediction = model.predict(X_instance)[0]

    contributions = dict(zip(X_instance.columns, shap_values[0]))

    return {
        'prediction': prediction,
        'base_value': base_value,
        'feature_contributions': contributions
    }


def get_force_plot_data(
    model: Any,
    X: pd.DataFrame,
    idx: int = 0
) -> Dict:
    """
    Get data for SHAP force plot.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        idx: Index of instance to explain.

    Returns:
        Dictionary with force plot data.
    """
    explainer = create_shap_explainer(model, X)
    shap_values = calculate_shap_values(model, X)
    base_value = get_shap_base_value(model, X)

    return {
        'base_value': base_value,
        'shap_values': shap_values[idx],
        'feature_names': list(X.columns),
        'feature_values': X.iloc[idx].values
    }


def get_waterfall_data(
    model: Any,
    X: pd.DataFrame,
    idx: int = 0
) -> Dict:
    """
    Get data for waterfall plot.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        idx: Index of instance.

    Returns:
        Dictionary with waterfall plot data.
    """
    shap_values = calculate_shap_values(model, X)
    base_value = get_shap_base_value(model, X)

    values = shap_values[idx]
    features = list(X.columns)

    # Sort by absolute value
    sorted_idx = np.argsort(np.abs(values))[::-1]
    sorted_features = [features[i] for i in sorted_idx]
    sorted_values = values[sorted_idx]

    # Calculate cumulative
    cumulative = np.cumsum(sorted_values) + base_value

    return {
        'features': sorted_features,
        'values': sorted_values,
        'cumulative': cumulative,
        'base_value': base_value
    }


def get_shap_interactions(
    model: Any,
    X: pd.DataFrame
) -> np.ndarray:
    """
    Calculate SHAP interaction values.

    Args:
        model: Fitted model.
        X: Feature DataFrame.

    Returns:
        Array of shape (n_samples, n_features, n_features).
    """
    explainer = shap.TreeExplainer(model)
    interaction_values = explainer.shap_interaction_values(X)

    if isinstance(interaction_values, list):
        interaction_values = interaction_values[0]

    return interaction_values


def get_top_interactions(
    model: Any,
    X: pd.DataFrame,
    n: int = 10
) -> List[Tuple[Tuple[str, str], float]]:
    """
    Get top feature interactions.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        n: Number of top interactions.

    Returns:
        List of ((feature1, feature2), importance) tuples.
    """
    interactions = get_shap_interactions(model, X)

    # Average absolute interaction values
    avg_interactions = np.abs(interactions).mean(axis=0)

    # Get unique pairs (exclude diagonal and duplicates)
    pairs = []
    for i in range(len(X.columns)):
        for j in range(i + 1, len(X.columns)):
            pairs.append(((X.columns[i], X.columns[j]), avg_interactions[i, j]))

    # Sort by importance
    pairs.sort(key=lambda x: x[1], reverse=True)

    return pairs[:n]


def get_dependence_data(
    model: Any,
    X: pd.DataFrame,
    feature: str,
    interaction_feature: Optional[str] = None
) -> Dict:
    """
    Get data for SHAP dependence plot.

    Args:
        model: Fitted model.
        X: Feature DataFrame.
        feature: Main feature to analyze.
        interaction_feature: Optional interaction feature.

    Returns:
        Dictionary with dependence plot data.
    """
    shap_values = calculate_shap_values(model, X)
    feature_idx = list(X.columns).index(feature)

    result = {
        'feature_values': X[feature].values,
        'shap_values': shap_values[:, feature_idx]
    }

    if interaction_feature is not None:
        result['interaction_values'] = X[interaction_feature].values

    return result


def check_shap_consistency(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5
) -> Dict:
    """
    Check SHAP importance consistency across CV folds.

    Args:
        model: Model class/instance to clone.
        X: Feature DataFrame.
        y: Target Series.
        cv: Number of folds.

    Returns:
        Dictionary with consistency analysis.
    """
    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    fold_importances = []

    for train_idx, _ in kfold.split(X):
        X_fold = X.iloc[train_idx]
        y_fold = y.iloc[train_idx]

        # Clone and fit model
        from model import HousingRegressor
        fold_model = HousingRegressor(model.model_type, **model.params)
        fold_model.fit(X_fold, y_fold)

        # Get SHAP importance
        importance = get_shap_feature_importance(fold_model.model, X_fold)
        fold_importances.append(importance)

    # Calculate variance across folds
    importance_df = pd.DataFrame(fold_importances)
    variance = importance_df.var()
    mean_variance = variance.mean()

    return {
        'is_consistent': mean_variance < 0.01,  # Threshold for consistency
        'importance_variance': dict(variance),
        'mean_variance': mean_variance
    }


def compare_train_test_shap(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Dict:
    """
    Compare SHAP importance between train and test sets.

    Args:
        model: Fitted model.
        X_train: Training features.
        X_test: Test features.

    Returns:
        Dictionary with comparison results.
    """
    train_importance = get_shap_feature_importance(model, X_train)
    test_importance = get_shap_feature_importance(model, X_test)

    # Calculate correlation
    train_vals = np.array([train_importance[f] for f in X_train.columns])
    test_vals = np.array([test_importance[f] for f in X_test.columns])

    correlation = np.corrcoef(train_vals, test_vals)[0, 1]

    return {
        'train_importance': train_importance,
        'test_importance': test_importance,
        'correlation': correlation,
        'is_similar': correlation > 0.8
    }


def calculate_permutation_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    return_std: bool = False
) -> Dict[str, Union[float, Tuple[float, float]]]:
    """
    Calculate permutation importance (model-agnostic).

    Args:
        model: Fitted model with predict method.
        X: Feature DataFrame.
        y: Target Series.
        n_repeats: Number of repetitions.
        return_std: Whether to return standard deviations.

    Returns:
        Dictionary of feature importances.
    """
    # Handle HousingRegressor wrapper
    if hasattr(model, 'model'):
        estimator = model.model
    else:
        estimator = model

    result = permutation_importance(
        estimator, X, y,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1
    )

    if return_std:
        return {
            col: (result.importances_mean[i], result.importances_std[i])
            for i, col in enumerate(X.columns)
        }
    else:
        return dict(zip(X.columns, result.importances_mean))


def get_summary_plot_data(model: Any, X: pd.DataFrame) -> Dict:
    """
    Get data for SHAP summary plot.

    Args:
        model: Fitted model.
        X: Feature DataFrame.

    Returns:
        Dictionary with summary plot data.
    """
    shap_values = calculate_shap_values(model, X)

    return {
        'shap_values': shap_values,
        'feature_names': list(X.columns),
        'feature_values': X.values
    }


def get_bar_plot_data(model: Any, X: pd.DataFrame) -> Dict:
    """
    Get data for SHAP bar plot.

    Args:
        model: Fitted model.
        X: Feature DataFrame.

    Returns:
        Dictionary with bar plot data.
    """
    importance = get_shap_feature_importance(model, X)

    # Sort by importance
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)

    return {
        'features': [item[0] for item in sorted_items],
        'importance': [item[1] for item in sorted_items]
    }
