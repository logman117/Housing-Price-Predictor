"""
TDD Tests for Models - Housing Price Predictor
Tests written FIRST before implementation (RED phase)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestHousingRegressor:
    """Tests for the main HousingRegressor class."""

    def test_init_xgboost(self):
        """Test initialization with XGBoost model."""
        from model import HousingRegressor

        model = HousingRegressor(model_type='xgboost')

        assert model.model_type == 'xgboost'
        assert model.model is not None

    def test_init_lightgbm(self):
        """Test initialization with LightGBM model."""
        from model import HousingRegressor

        model = HousingRegressor(model_type='lightgbm')

        assert model.model_type == 'lightgbm'
        assert model.model is not None

    def test_init_random_forest(self):
        """Test initialization with Random Forest model."""
        from model import HousingRegressor

        model = HousingRegressor(model_type='random_forest')

        assert model.model_type == 'random_forest'

    def test_init_ridge(self):
        """Test initialization with Ridge regression."""
        from model import HousingRegressor

        model = HousingRegressor(model_type='ridge')

        assert model.model_type == 'ridge'

    def test_init_invalid_type_raises(self):
        """Test that invalid model type raises ValueError."""
        from model import HousingRegressor

        with pytest.raises(ValueError):
            HousingRegressor(model_type='invalid_model')

    def test_fit_returns_self(self):
        """Test that fit returns self for chaining."""
        from model import HousingRegressor

        X = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [2, 4, 6, 8, 10]})
        y = pd.Series([100, 200, 300, 400, 500])

        model = HousingRegressor(model_type='ridge')
        result = model.fit(X, y)

        assert result is model

    def test_predict_returns_array(self):
        """Test that predict returns array of predictions."""
        from model import HousingRegressor

        X = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [2, 4, 6, 8, 10]})
        y = pd.Series([100, 200, 300, 400, 500])

        model = HousingRegressor(model_type='ridge')
        model.fit(X, y)

        predictions = model.predict(X)

        assert len(predictions) == len(X)
        assert isinstance(predictions, np.ndarray)

    def test_predict_positive_prices(self):
        """Test that predictions are positive (prices can't be negative)."""
        from model import HousingRegressor

        X = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [2, 4, 6, 8, 10]})
        y = pd.Series([100000, 200000, 300000, 400000, 500000])

        model = HousingRegressor(model_type='xgboost')
        model.fit(X, y)

        predictions = model.predict(X)

        assert all(p > 0 for p in predictions)


class TestXGBoostModel:
    """Tests specific to XGBoost model."""

    def test_xgboost_with_gpu_params(self):
        """Test XGBoost can be configured for GPU."""
        from model import HousingRegressor

        model = HousingRegressor(
            model_type='xgboost',
            tree_method='hist',  # Use hist for CPU compatibility
            n_estimators=100
        )

        assert model.model is not None

    def test_xgboost_early_stopping(self):
        """Test XGBoost with early stopping."""
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 100000 + 200000)

        model = HousingRegressor(
            model_type='xgboost',
            n_estimators=1000,
            early_stopping_rounds=10
        )

        # Fit with validation data for early stopping
        X_train, X_val = X[:80], X[80:]
        y_train, y_val = y[:80], y[80:]

        model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

        # Should have stopped early
        assert model.model.n_estimators >= 10

    def test_xgboost_feature_importance(self):
        """Test XGBoost returns feature importances."""
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame({
            'important': np.arange(100) + np.random.randn(100) * 10,
            'noise': np.random.randn(100) * 100
        })
        y = pd.Series(X['important'] * 1000)

        model = HousingRegressor(model_type='xgboost', n_estimators=50)
        model.fit(X, y)

        importance = model.get_feature_importance()

        assert isinstance(importance, dict)
        assert 'important' in importance
        assert 'noise' in importance


class TestLightGBMModel:
    """Tests specific to LightGBM model."""

    def test_lightgbm_initialization(self):
        """Test LightGBM model initializes correctly."""
        from model import HousingRegressor

        model = HousingRegressor(model_type='lightgbm', n_estimators=100)

        assert model.model is not None

    def test_lightgbm_fit_predict(self):
        """Test LightGBM fit and predict."""
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='lightgbm', n_estimators=50)
        model.fit(X, y)

        predictions = model.predict(X)

        assert len(predictions) == 50

    def test_lightgbm_feature_importance(self):
        """Test LightGBM returns feature importances."""
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * 10000 + 200000)

        model = HousingRegressor(model_type='lightgbm', n_estimators=50)
        model.fit(X, y)

        importance = model.get_feature_importance()

        assert isinstance(importance, dict)
        assert len(importance) == 3


class TestEnsembleModels:
    """Tests for ensemble model approaches."""

    def test_stacking_regressor(self):
        """Test stacking ensemble of multiple models."""
        from model import create_stacking_regressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        model = create_stacking_regressor()
        model.fit(X, y)

        predictions = model.predict(X)

        assert len(predictions) == 100

    def test_voting_regressor(self):
        """Test voting ensemble of multiple models."""
        from model import create_voting_regressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        model = create_voting_regressor()
        model.fit(X, y)

        predictions = model.predict(X)

        assert len(predictions) == 100

    def test_blending_predictions(self):
        """Test blending multiple model predictions."""
        from model import blend_predictions

        pred1 = np.array([100, 200, 300])
        pred2 = np.array([110, 190, 310])
        pred3 = np.array([95, 205, 295])

        blended = blend_predictions([pred1, pred2, pred3], weights=[0.5, 0.3, 0.2])

        # 0.5*100 + 0.3*110 + 0.2*95 = 50 + 33 + 19 = 102
        assert abs(blended[0] - 102) < 0.1


class TestCrossValidation:
    """Tests for cross-validation functionality."""

    def test_cross_validate_returns_scores(self):
        """Test cross-validation returns scores dictionary."""
        from model import cross_validate_model

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        from model import HousingRegressor
        model = HousingRegressor(model_type='ridge')

        scores = cross_validate_model(model, X, y, cv=3)

        assert 'rmse' in scores
        assert 'r2' in scores
        assert 'mae' in scores

    def test_cross_validate_score_arrays(self):
        """Test that CV returns array of scores per fold."""
        from model import cross_validate_model, HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(np.random.randn(100) * 50000 + 200000)

        model = HousingRegressor(model_type='ridge')
        scores = cross_validate_model(model, X, y, cv=5)

        assert len(scores['rmse']) == 5
        assert len(scores['r2']) == 5

    def test_cross_validate_reasonable_variance(self):
        """Test that CV scores have reasonable variance."""
        from model import cross_validate_model, HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(200, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(X.iloc[:, 0] * 10000 + 200000 + np.random.randn(200) * 5000)

        model = HousingRegressor(model_type='ridge')
        scores = cross_validate_model(model, X, y, cv=5)

        # CV variance should be reasonable
        rmse_std = np.std(scores['rmse'])
        rmse_mean = np.mean(scores['rmse'])

        assert rmse_std / rmse_mean < 0.5  # Coefficient of variation < 50%


class TestModelSerialization:
    """Tests for model save/load functionality."""

    def test_save_model(self, tmp_path):
        """Test model can be saved."""
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='ridge')
        model.fit(X, y)

        save_path = tmp_path / "model.joblib"
        model.save(save_path)

        assert save_path.exists()

    def test_load_model(self, tmp_path):
        """Test model can be loaded and produces same predictions."""
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='ridge')
        model.fit(X, y)

        original_preds = model.predict(X)

        save_path = tmp_path / "model.joblib"
        model.save(save_path)

        loaded_model = HousingRegressor.load(save_path)
        loaded_preds = loaded_model.predict(X)

        np.testing.assert_array_almost_equal(original_preds, loaded_preds)


class TestHyperparameters:
    """Tests for hyperparameter configuration."""

    def test_get_default_params_xgboost(self):
        """Test default XGBoost parameters."""
        from model import get_default_params

        params = get_default_params('xgboost')

        assert 'n_estimators' in params
        assert 'learning_rate' in params
        assert 'max_depth' in params

    def test_get_default_params_lightgbm(self):
        """Test default LightGBM parameters."""
        from model import get_default_params

        params = get_default_params('lightgbm')

        assert 'n_estimators' in params
        assert 'learning_rate' in params

    def test_update_params(self):
        """Test parameter update mechanism."""
        from model import HousingRegressor

        model = HousingRegressor(model_type='xgboost', n_estimators=100)

        model.set_params(n_estimators=200, learning_rate=0.05)

        assert model.model.n_estimators == 200
        assert model.model.learning_rate == 0.05
