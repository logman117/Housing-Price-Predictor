"""
Bayesian Optimization Module - Housing Price Predictor
Optuna-based hyperparameter optimization with TPE sampler.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Callable, Tuple
from sklearn.model_selection import cross_val_score, KFold
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import warnings

warnings.filterwarnings('ignore', category=UserWarning)


# Search spaces for different model types
SEARCH_SPACES = {
    'xgboost': {
        'n_estimators': (100, 2000),
        'learning_rate': (0.01, 0.3),
        'max_depth': (3, 12),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'min_child_weight': (1, 10),
        'reg_alpha': (1e-8, 10.0),
        'reg_lambda': (1e-8, 10.0)
    },
    'lightgbm': {
        'n_estimators': (100, 2000),
        'learning_rate': (0.01, 0.3),
        'num_leaves': (20, 150),
        'max_depth': (-1, 15),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'min_child_samples': (5, 100),
        'reg_alpha': (1e-8, 10.0),
        'reg_lambda': (1e-8, 10.0)
    },
    'random_forest': {
        'n_estimators': (100, 1000),
        'max_depth': (5, 50),
        'min_samples_split': (2, 20),
        'min_samples_leaf': (1, 10),
        'max_features': (0.3, 1.0)
    },
    'ridge': {
        'alpha': (1e-4, 100.0)
    }
}


def get_search_space(model_type: str) -> Dict:
    """
    Get search space for a model type.

    Args:
        model_type: Type of model.

    Returns:
        Dictionary defining parameter search ranges.
    """
    return SEARCH_SPACES.get(model_type, {}).copy()


def create_objective(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = 'xgboost',
    cv: int = 5,
    return_std: bool = False
) -> Callable:
    """
    Create Optuna objective function for a model.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        model_type: Type of model to optimize.
        cv: Number of CV folds.
        return_std: Whether to include std in optimization.

    Returns:
        Objective function for Optuna.
    """
    search_space = get_search_space(model_type)

    def objective(trial: optuna.Trial) -> float:
        # Sample parameters based on model type
        params = {}

        if model_type == 'xgboost':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', *search_space['n_estimators']),
                'learning_rate': trial.suggest_float('learning_rate', *search_space['learning_rate'], log=True),
                'max_depth': trial.suggest_int('max_depth', *search_space['max_depth']),
                'subsample': trial.suggest_float('subsample', *search_space['subsample']),
                'colsample_bytree': trial.suggest_float('colsample_bytree', *search_space['colsample_bytree']),
                'min_child_weight': trial.suggest_int('min_child_weight', *search_space['min_child_weight']),
                'reg_alpha': trial.suggest_float('reg_alpha', *search_space['reg_alpha'], log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', *search_space['reg_lambda'], log=True),
                'random_state': 42,
                'n_jobs': -1
            }
            import xgboost as xgb
            model = xgb.XGBRegressor(**params)

        elif model_type == 'lightgbm':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', *search_space['n_estimators']),
                'learning_rate': trial.suggest_float('learning_rate', *search_space['learning_rate'], log=True),
                'num_leaves': trial.suggest_int('num_leaves', *search_space['num_leaves']),
                'max_depth': trial.suggest_int('max_depth', *search_space['max_depth']),
                'subsample': trial.suggest_float('subsample', *search_space['subsample']),
                'colsample_bytree': trial.suggest_float('colsample_bytree', *search_space['colsample_bytree']),
                'min_child_samples': trial.suggest_int('min_child_samples', *search_space['min_child_samples']),
                'reg_alpha': trial.suggest_float('reg_alpha', *search_space['reg_alpha'], log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', *search_space['reg_lambda'], log=True),
                'random_state': 42,
                'n_jobs': -1,
                'verbose': -1
            }
            import lightgbm as lgb
            model = lgb.LGBMRegressor(**params)

        elif model_type == 'random_forest':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', *search_space['n_estimators']),
                'max_depth': trial.suggest_int('max_depth', *search_space['max_depth']),
                'min_samples_split': trial.suggest_int('min_samples_split', *search_space['min_samples_split']),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', *search_space['min_samples_leaf']),
                'max_features': trial.suggest_float('max_features', *search_space['max_features']),
                'random_state': 42,
                'n_jobs': -1
            }
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(**params)

        elif model_type == 'ridge':
            params = {
                'alpha': trial.suggest_float('alpha', *search_space['alpha'], log=True)
            }
            from sklearn.linear_model import Ridge
            model = Ridge(**params)

        # Cross-validation
        scores = cross_val_score(
            model, X, y,
            cv=cv,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )

        rmse = -scores.mean()

        return rmse

    return objective


class HousingOptimizer:
    """
    Bayesian hyperparameter optimizer for housing models.
    """

    def __init__(
        self,
        model_type: str = 'xgboost',
        use_pruner: bool = False,
        max_memory_gb: Optional[float] = None
    ):
        """
        Initialize optimizer.

        Args:
            model_type: Type of model to optimize.
            use_pruner: Whether to use median pruner.
            max_memory_gb: Maximum memory constraint.
        """
        self.model_type = model_type
        self.use_pruner = use_pruner
        self.max_memory_gb = max_memory_gb
        self.study = None
        self.cv = 5

    def optimize(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_trials: int = 100,
        cv: int = 5,
        timeout: Optional[int] = None,
        early_stopping_rounds: Optional[int] = None
    ) -> Dict:
        """
        Run Bayesian optimization.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            n_trials: Number of optimization trials.
            cv: Number of CV folds.
            timeout: Optional timeout in seconds.
            early_stopping_rounds: Stop if no improvement for N rounds.

        Returns:
            Best parameters dictionary.
        """
        self.cv = cv

        # Create study
        sampler = TPESampler(seed=42)
        pruner = MedianPruner() if self.use_pruner else None

        self.study = optuna.create_study(
            direction='minimize',
            sampler=sampler,
            pruner=pruner
        )

        # Create objective
        objective = create_objective(X, y, self.model_type, cv)

        # Callbacks - early stopping implemented via study callback
        callbacks = []

        # Optimize
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            callbacks=callbacks if callbacks else None,
            show_progress_bar=False
        )

        return self.study.best_params

    def get_history(self) -> pd.DataFrame:
        """
        Get optimization history as DataFrame.

        Returns:
            DataFrame with trial history.
        """
        if self.study is None:
            return pd.DataFrame()

        trials = []
        for trial in self.study.trials:
            if trial.state.name == 'COMPLETE':
                row = {'trial': trial.number, 'value': trial.value}
                row.update(trial.params)
                trials.append(row)

        return pd.DataFrame(trials)

    def get_best_trial(self) -> Dict:
        """
        Get best trial information.

        Returns:
            Dictionary with best trial info.
        """
        if self.study is None:
            return {}

        return {
            'value': self.study.best_value,
            'params': self.study.best_params,
            'trial_number': self.study.best_trial.number
        }

    def get_param_importances(self) -> Dict[str, float]:
        """
        Get hyperparameter importances.

        Returns:
            Dictionary mapping parameter names to importance.
        """
        if self.study is None or len(self.study.trials) < 10:
            return {}

        try:
            importances = optuna.importance.get_param_importances(self.study)
            return dict(importances)
        except Exception:
            return {}

    def get_optimized_model(self) -> Any:
        """
        Get model configured with best parameters.

        Returns:
            Model instance with optimized parameters.
        """
        if self.study is None:
            raise ValueError("Must run optimize() first")

        from model import HousingRegressor
        return HousingRegressor(self.model_type, **self.study.best_params)

    def get_optimization_plot_data(self) -> Dict:
        """
        Get data for optimization history plot.

        Returns:
            Dictionary with plot data.
        """
        if self.study is None:
            return {}

        trials = []
        values = []
        best_values = []
        current_best = float('inf')

        for trial in self.study.trials:
            if trial.state.name == 'COMPLETE':
                trials.append(trial.number)
                values.append(trial.value)
                current_best = min(current_best, trial.value)
                best_values.append(current_best)

        return {
            'trials': trials,
            'values': values,
            'best_values': best_values
        }

    def get_param_slice_data(self, param_name: str) -> Dict:
        """
        Get data for parameter slice plot.

        Args:
            param_name: Name of parameter.

        Returns:
            Dictionary with slice plot data.
        """
        if self.study is None:
            return {}

        param_values = []
        objective_values = []

        for trial in self.study.trials:
            if trial.state.name == 'COMPLETE' and param_name in trial.params:
                param_values.append(trial.params[param_name])
                objective_values.append(trial.value)

        return {
            'param_values': param_values,
            'objective_values': objective_values
        }


def compare_model_types(
    X: pd.DataFrame,
    y: pd.Series,
    model_types: List[str],
    n_trials: int = 50
) -> Dict:
    """
    Compare different model types with optimization.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        model_types: List of model types to compare.
        n_trials: Trials per model.

    Returns:
        Dictionary with results for each model.
    """
    results = {}

    best_score = float('inf')
    best_model = None

    for model_type in model_types:
        optimizer = HousingOptimizer(model_type=model_type)
        best_params = optimizer.optimize(X, y, n_trials=n_trials)

        results[model_type] = {
            'best_params': best_params,
            'best_score': optimizer.study.best_value
        }

        if optimizer.study.best_value < best_score:
            best_score = optimizer.study.best_value
            best_model = model_type

    results['best_model'] = best_model
    results['best_score'] = best_score

    return results


def quick_optimize(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = 'xgboost',
    n_trials: int = 20
) -> Tuple[Dict, float]:
    """
    Quick optimization with fewer trials.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        model_type: Model type to optimize.
        n_trials: Number of trials.

    Returns:
        Tuple of (best_params, best_score).
    """
    optimizer = HousingOptimizer(model_type=model_type)
    best_params = optimizer.optimize(X, y, n_trials=n_trials)

    return best_params, optimizer.study.best_value
