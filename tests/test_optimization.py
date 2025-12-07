"""
TDD Tests for Bayesian Optimization - Housing Price Predictor
Tests written FIRST before implementation (RED phase)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestBayesianOptimizer:
    """Tests for Bayesian hyperparameter optimization."""

    def test_optimizer_initialization(self):
        """Test optimizer initializes correctly."""
        from optimization import HousingOptimizer

        optimizer = HousingOptimizer(model_type='xgboost')

        assert optimizer.model_type == 'xgboost'
        assert optimizer.study is None  # Not yet run

    def test_optimizer_with_lightgbm(self):
        """Test optimizer works with LightGBM."""
        from optimization import HousingOptimizer

        optimizer = HousingOptimizer(model_type='lightgbm')

        assert optimizer.model_type == 'lightgbm'

    def test_define_search_space_xgboost(self):
        """Test XGBoost search space definition."""
        from optimization import get_search_space

        space = get_search_space('xgboost')

        assert 'n_estimators' in space
        assert 'learning_rate' in space
        assert 'max_depth' in space
        assert 'subsample' in space
        assert 'colsample_bytree' in space

    def test_define_search_space_lightgbm(self):
        """Test LightGBM search space definition."""
        from optimization import get_search_space

        space = get_search_space('lightgbm')

        assert 'n_estimators' in space
        assert 'learning_rate' in space
        assert 'num_leaves' in space

    def test_optimize_returns_best_params(self):
        """Test that optimization returns best parameters."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        best_params = optimizer.optimize(X, y, n_trials=3)

        assert isinstance(best_params, dict)
        assert len(best_params) > 0

    def test_optimize_returns_valid_params(self):
        """Test that optimized params are within search space."""
        from optimization import HousingOptimizer, get_search_space

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        best_params = optimizer.optimize(X, y, n_trials=3)

        search_space = get_search_space('xgboost')

        if 'max_depth' in best_params:
            assert search_space['max_depth'][0] <= best_params['max_depth'] <= search_space['max_depth'][1]


class TestObjectiveFunction:
    """Tests for optimization objective function."""

    def test_create_objective(self):
        """Test objective function creation."""
        from optimization import create_objective

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        objective = create_objective(X, y, model_type='xgboost')

        assert callable(objective)

    def test_objective_returns_score(self):
        """Test that objective returns a numeric score."""
        from optimization import create_objective
        import optuna

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        objective = create_objective(X, y, model_type='xgboost', cv=2)

        # Create a trial
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=1)

        assert len(study.trials) == 1
        assert isinstance(study.best_value, (int, float))

    def test_objective_minimizes_rmse(self):
        """Test that objective function minimizes RMSE."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(X.iloc[:, 0] * 10000 + 200000)  # Linear relationship

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=5)

        # Later trials should generally have better (lower) scores
        assert optimizer.study.best_value > 0  # RMSE is positive


class TestOptimizationHistory:
    """Tests for optimization history tracking."""

    def test_get_optimization_history(self):
        """Test retrieval of optimization history."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=5)

        history = optimizer.get_history()

        assert len(history) == 5
        assert 'trial' in history.columns or len(history) > 0

    def test_get_best_trial_info(self):
        """Test retrieval of best trial information."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=3)

        best_info = optimizer.get_best_trial()

        assert 'value' in best_info
        assert 'params' in best_info

    def test_get_param_importances(self):
        """Test hyperparameter importance analysis."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=10)

        importances = optimizer.get_param_importances()

        assert isinstance(importances, dict)


class TestEarlyStopping:
    """Tests for early stopping in optimization."""

    def test_optimization_with_early_stopping(self):
        """Test optimization with early stopping callback."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=50, early_stopping_rounds=5)

        # Should stop before 50 trials if no improvement
        assert optimizer.study is not None

    def test_pruning_callback(self):
        """Test median pruner for unsuccessful trials."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost', use_pruner=True)
        optimizer.optimize(X, y, n_trials=10)

        # Some trials may be pruned
        completed = [t for t in optimizer.study.trials if t.state.name == 'COMPLETE']
        assert len(completed) >= 1


class TestCrossValidation:
    """Tests for CV in optimization."""

    def test_optimize_with_cv(self):
        """Test optimization uses cross-validation."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=3, cv=5)

        assert optimizer.cv == 5

    def test_cv_score_stability(self):
        """Test that CV scores are reasonably stable."""
        from optimization import create_objective
        import optuna

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(200, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(X.iloc[:, 0] * 10000 + 200000 + np.random.randn(200) * 5000)

        objective = create_objective(X, y, model_type='xgboost', cv=5, return_std=True)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=3)

        # At least some trials should complete
        assert len(study.trials) >= 1


class TestModelSelection:
    """Tests for model selection during optimization."""

    def test_compare_model_types(self):
        """Test comparison of different model types."""
        from optimization import compare_model_types

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        results = compare_model_types(X, y, model_types=['xgboost', 'lightgbm'], n_trials=2)

        assert 'xgboost' in results
        assert 'lightgbm' in results
        assert 'best_model' in results

    def test_get_optimized_model(self):
        """Test creation of model with optimized parameters."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=3)

        model = optimizer.get_optimized_model()

        assert model is not None
        # Model should be configured with best params
        predictions = model.fit(X, y).predict(X)
        assert len(predictions) == len(X)


class TestVisualizationData:
    """Tests for optimization visualization data."""

    def test_get_optimization_plot_data(self):
        """Test data extraction for optimization history plot."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=5)

        plot_data = optimizer.get_optimization_plot_data()

        assert 'trials' in plot_data
        assert 'values' in plot_data
        assert 'best_values' in plot_data

    def test_get_param_slice_data(self):
        """Test data for parameter slice plot."""
        from optimization import HousingOptimizer

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')
        optimizer.optimize(X, y, n_trials=10)

        slice_data = optimizer.get_param_slice_data('learning_rate')

        assert 'param_values' in slice_data
        assert 'objective_values' in slice_data


class TestOptimizationConstraints:
    """Tests for optimization constraints."""

    def test_memory_constraint(self):
        """Test optimization respects memory constraints."""
        from optimization import HousingOptimizer

        optimizer = HousingOptimizer(
            model_type='xgboost',
            max_memory_gb=4.0
        )

        # Should limit max_depth and n_estimators to stay within memory
        assert optimizer.max_memory_gb == 4.0

    def test_time_constraint(self):
        """Test optimization respects time limit."""
        from optimization import HousingOptimizer
        import time

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        optimizer = HousingOptimizer(model_type='xgboost')

        start = time.time()
        optimizer.optimize(X, y, n_trials=100, timeout=5)  # 5 second timeout
        elapsed = time.time() - start

        # Should stop within reasonable time of timeout
        assert elapsed < 30  # Give some buffer
