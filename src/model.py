"""
Model Module - Housing Price Predictor
Implements regression models with GPU support for XGBoost/LightGBM.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import joblib

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.model_selection import cross_val_score, KFold
import xgboost as xgb
import lightgbm as lgb


# Default hyperparameters
DEFAULT_PARAMS = {
    'xgboost': {
        'n_estimators': 500,
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': -1
    },
    'lightgbm': {
        'n_estimators': 500,
        'learning_rate': 0.05,
        'max_depth': -1,
        'num_leaves': 31,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_samples': 20,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    },
    'random_forest': {
        'n_estimators': 200,
        'max_depth': None,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': 42,
        'n_jobs': -1
    },
    'ridge': {
        'alpha': 1.0,
        'random_state': 42
    },
    'lasso': {
        'alpha': 1.0,
        'random_state': 42
    },
    'elasticnet': {
        'alpha': 1.0,
        'l1_ratio': 0.5,
        'random_state': 42
    }
}


def get_default_params(model_type: str) -> Dict:
    """
    Get default parameters for a model type.

    Args:
        model_type: Type of model.

    Returns:
        Dictionary of default parameters.
    """
    return DEFAULT_PARAMS.get(model_type, {}).copy()


class HousingRegressor:
    """
    Unified regressor class supporting multiple model types.

    Supports: xgboost, lightgbm, random_forest, ridge, lasso, elasticnet
    """

    VALID_TYPES = ['xgboost', 'lightgbm', 'random_forest', 'ridge', 'lasso', 'elasticnet']

    def __init__(self, model_type: str = 'xgboost', **kwargs):
        """
        Initialize regressor with specified model type.

        Args:
            model_type: Type of model to use.
            **kwargs: Additional model parameters.
        """
        if model_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid model type: {model_type}. Must be one of {self.VALID_TYPES}")

        self.model_type = model_type
        self.params = get_default_params(model_type)
        self.params.update(kwargs)
        self.model = None
        self.feature_names = None

        self._create_model()

    def _create_model(self):
        """Create the underlying model based on type."""
        if self.model_type == 'xgboost':
            self.model = xgb.XGBRegressor(**self.params)
        elif self.model_type == 'lightgbm':
            self.model = lgb.LGBMRegressor(**self.params)
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(**self.params)
        elif self.model_type == 'ridge':
            self.model = Ridge(**self.params)
        elif self.model_type == 'lasso':
            self.model = Lasso(**self.params)
        elif self.model_type == 'elasticnet':
            self.model = ElasticNet(**self.params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: Optional[List[Tuple]] = None,
        **kwargs
    ) -> 'HousingRegressor':
        """
        Fit the model to training data.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            eval_set: Validation set for early stopping (XGBoost/LightGBM).
            **kwargs: Additional fit parameters.

        Returns:
            Self for chaining.
        """
        self.feature_names = X.columns.tolist() if hasattr(X, 'columns') else None

        if self.model_type in ['xgboost', 'lightgbm'] and eval_set is not None:
            self.model.fit(X, y, eval_set=eval_set, verbose=False, **kwargs)
        else:
            self.model.fit(X, y)

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature DataFrame.

        Returns:
            Array of predictions.
        """
        predictions = self.model.predict(X)

        # Ensure positive predictions for prices
        predictions = np.maximum(predictions, 0)

        return predictions

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importances from the model.

        Returns:
            Dictionary mapping feature names to importance values.
        """
        if self.feature_names is None:
            return {}

        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_)
        else:
            return {}

        return dict(zip(self.feature_names, importances))

    def set_params(self, **params):
        """Update model parameters."""
        self.params.update(params)
        self.model.set_params(**params)

    def save(self, filepath: Union[str, Path]):
        """Save model to file."""
        joblib.dump({
            'model': self.model,
            'model_type': self.model_type,
            'params': self.params,
            'feature_names': self.feature_names
        }, filepath)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'HousingRegressor':
        """Load model from file."""
        data = joblib.load(filepath)

        instance = cls.__new__(cls)
        instance.model = data['model']
        instance.model_type = data['model_type']
        instance.params = data['params']
        instance.feature_names = data['feature_names']

        return instance


def create_stacking_regressor(
    base_models: Optional[List] = None,
    final_estimator: Optional[Any] = None
) -> StackingRegressor:
    """
    Create a stacking ensemble regressor.

    Args:
        base_models: List of (name, model) tuples for base estimators.
        final_estimator: Meta-learner model.

    Returns:
        Configured StackingRegressor.
    """
    if base_models is None:
        base_models = [
            ('ridge', Ridge(alpha=1.0)),
            ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
            ('xgb', xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42))
        ]

    if final_estimator is None:
        final_estimator = Ridge(alpha=1.0)

    return StackingRegressor(
        estimators=base_models,
        final_estimator=final_estimator,
        cv=5,
        n_jobs=-1
    )


def create_voting_regressor(
    models: Optional[List] = None,
    weights: Optional[List[float]] = None
) -> VotingRegressor:
    """
    Create a voting ensemble regressor.

    Args:
        models: List of (name, model) tuples.
        weights: Weights for each model's predictions.

    Returns:
        Configured VotingRegressor.
    """
    if models is None:
        models = [
            ('ridge', Ridge(alpha=1.0)),
            ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
            ('xgb', xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42))
        ]

    return VotingRegressor(
        estimators=models,
        weights=weights,
        n_jobs=-1
    )


def blend_predictions(
    predictions: List[np.ndarray],
    weights: Optional[List[float]] = None
) -> np.ndarray:
    """
    Blend multiple model predictions with weights.

    Args:
        predictions: List of prediction arrays.
        weights: Weights for each model. Equal weights if None.

    Returns:
        Blended prediction array.
    """
    if weights is None:
        weights = [1.0 / len(predictions)] * len(predictions)

    weights = np.array(weights)
    weights = weights / weights.sum()  # Normalize

    blended = np.zeros_like(predictions[0], dtype=float)
    for pred, weight in zip(predictions, weights):
        blended += pred * weight

    return blended


def cross_validate_model(
    model: HousingRegressor,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5
) -> Dict[str, np.ndarray]:
    """
    Perform cross-validation on a model.

    Args:
        model: HousingRegressor instance.
        X: Feature DataFrame.
        y: Target Series.
        cv: Number of folds.

    Returns:
        Dictionary with arrays of scores per fold.
    """
    from sklearn.metrics import make_scorer, mean_squared_error, mean_absolute_error, r2_score

    kfold = KFold(n_splits=cv, shuffle=True, random_state=42)

    rmse_scores = []
    mae_scores = []
    r2_scores = []

    for train_idx, val_idx in kfold.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Clone model for this fold
        fold_model = HousingRegressor(model.model_type, **model.params)
        fold_model.fit(X_train, y_train)

        predictions = fold_model.predict(X_val)

        rmse_scores.append(np.sqrt(mean_squared_error(y_val, predictions)))
        mae_scores.append(mean_absolute_error(y_val, predictions))
        r2_scores.append(r2_score(y_val, predictions))

    return {
        'rmse': np.array(rmse_scores),
        'mae': np.array(mae_scores),
        'r2': np.array(r2_scores)
    }


def train_multiple_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_types: List[str] = None
) -> Dict[str, HousingRegressor]:
    """
    Train multiple model types and return them.

    Args:
        X_train: Training features.
        y_train: Training target.
        model_types: List of model types to train.

    Returns:
        Dictionary mapping model type to trained model.
    """
    if model_types is None:
        model_types = ['xgboost', 'lightgbm', 'ridge', 'random_forest']

    trained_models = {}

    for model_type in model_types:
        model = HousingRegressor(model_type=model_type)
        model.fit(X_train, y_train)
        trained_models[model_type] = model

    return trained_models
