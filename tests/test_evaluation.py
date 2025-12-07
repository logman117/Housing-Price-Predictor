"""
TDD Tests for Evaluation - Housing Price Predictor
Tests written FIRST before implementation (RED phase)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestRegressionMetrics:
    """Tests for regression evaluation metrics."""

    def test_rmse_perfect_predictions(self):
        """Test RMSE is 0 for perfect predictions."""
        from evaluation import calculate_rmse

        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([100, 200, 300, 400, 500])

        rmse = calculate_rmse(y_true, y_pred)

        assert rmse == 0.0

    def test_rmse_known_error(self):
        """Test RMSE calculation with known error."""
        from evaluation import calculate_rmse

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 200, 290])  # Errors: 10, 0, 10

        rmse = calculate_rmse(y_true, y_pred)

        # RMSE = sqrt((100 + 0 + 100) / 3) = sqrt(200/3) ≈ 8.165
        assert abs(rmse - 8.165) < 0.01

    def test_mae_perfect_predictions(self):
        """Test MAE is 0 for perfect predictions."""
        from evaluation import calculate_mae

        y_true = np.array([100, 200, 300])
        y_pred = np.array([100, 200, 300])

        mae = calculate_mae(y_true, y_pred)

        assert mae == 0.0

    def test_mae_known_error(self):
        """Test MAE calculation with known error."""
        from evaluation import calculate_mae

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 200, 290])  # Errors: 10, 0, 10

        mae = calculate_mae(y_true, y_pred)

        # MAE = (10 + 0 + 10) / 3 ≈ 6.67
        assert abs(mae - 6.667) < 0.01

    def test_r2_perfect_predictions(self):
        """Test R² is 1.0 for perfect predictions."""
        from evaluation import calculate_r2

        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([100, 200, 300, 400, 500])

        r2 = calculate_r2(y_true, y_pred)

        assert abs(r2 - 1.0) < 0.001

    def test_r2_mean_prediction(self):
        """Test R² is 0 when predicting mean."""
        from evaluation import calculate_r2

        y_true = np.array([100, 200, 300, 400, 500])
        mean_pred = np.full_like(y_true, y_true.mean(), dtype=float)

        r2 = calculate_r2(y_true, mean_pred)

        assert abs(r2) < 0.001

    def test_mape_calculation(self):
        """Test Mean Absolute Percentage Error."""
        from evaluation import calculate_mape

        y_true = np.array([100, 200, 400])
        y_pred = np.array([110, 200, 360])  # 10%, 0%, 10% error

        mape = calculate_mape(y_true, y_pred)

        # MAPE = (10% + 0% + 10%) / 3 ≈ 6.67%
        assert abs(mape - 6.667) < 0.1

    def test_rmsle_calculation(self):
        """Test Root Mean Squared Log Error (Kaggle metric)."""
        from evaluation import calculate_rmsle

        y_true = np.array([100, 200, 300])
        y_pred = np.array([100, 200, 300])

        rmsle = calculate_rmsle(y_true, y_pred)

        assert rmsle == 0.0


class TestEvaluationReport:
    """Tests for comprehensive evaluation reports."""

    def test_evaluate_returns_all_metrics(self):
        """Test that evaluate returns all required metrics."""
        from evaluation import evaluate_predictions

        y_true = np.array([100000, 200000, 300000, 400000, 500000])
        y_pred = np.array([110000, 190000, 310000, 390000, 510000])

        metrics = evaluate_predictions(y_true, y_pred)

        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'r2' in metrics
        assert 'mape' in metrics

    def test_evaluate_with_dataframe(self):
        """Test evaluation with pandas Series input."""
        from evaluation import evaluate_predictions

        y_true = pd.Series([100000, 200000, 300000])
        y_pred = pd.Series([110000, 190000, 310000])

        metrics = evaluate_predictions(y_true, y_pred)

        assert isinstance(metrics, dict)
        assert metrics['rmse'] > 0


class TestOverfittingDetection:
    """Tests for overfitting detection."""

    def test_check_overfitting_not_overfit(self):
        """Test detection when model is not overfitting."""
        from evaluation import check_overfitting

        train_rmse = 20000
        test_rmse = 22000  # 10% gap

        result = check_overfitting(train_rmse, test_rmse, threshold=0.15)

        assert result['is_overfit'] == False
        assert 'gap' in result

    def test_check_overfitting_is_overfit(self):
        """Test detection when model is overfitting."""
        from evaluation import check_overfitting

        train_rmse = 15000
        test_rmse = 30000  # 100% gap

        result = check_overfitting(train_rmse, test_rmse, threshold=0.15)

        assert result['is_overfit'] == True

    def test_check_overfitting_gap_calculation(self):
        """Test gap percentage calculation."""
        from evaluation import check_overfitting

        train_rmse = 20000
        test_rmse = 25000  # 25% gap

        result = check_overfitting(train_rmse, test_rmse)

        expected_gap = (25000 - 20000) / 20000  # 0.25
        assert abs(result['gap'] - expected_gap) < 0.001

    def test_cv_variance_check_stable(self):
        """Test CV variance check for stable model."""
        from evaluation import check_cv_variance

        cv_scores = np.array([20000, 21000, 19500, 20500, 20000])

        result = check_cv_variance(cv_scores, threshold=5000)

        assert result['is_stable'] == True
        assert 'std' in result
        assert 'mean' in result

    def test_cv_variance_check_unstable(self):
        """Test CV variance check for unstable model."""
        from evaluation import check_cv_variance

        cv_scores = np.array([10000, 30000, 15000, 40000, 20000])

        result = check_cv_variance(cv_scores, threshold=5000)

        assert result['is_stable'] == False


class TestResidualAnalysis:
    """Tests for residual analysis."""

    def test_calculate_residuals(self):
        """Test residual calculation."""
        from evaluation import calculate_residuals

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 200, 280])

        residuals = calculate_residuals(y_true, y_pred)

        np.testing.assert_array_equal(residuals, np.array([-10, 0, 20]))

    def test_residual_statistics(self):
        """Test residual statistics calculation."""
        from evaluation import get_residual_stats

        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([110, 190, 310, 390, 510])

        stats = get_residual_stats(y_true, y_pred)

        assert 'mean' in stats
        assert 'std' in stats
        assert 'median' in stats
        assert 'min' in stats
        assert 'max' in stats

    def test_residual_mean_near_zero(self):
        """Test that good model has residual mean near zero."""
        from evaluation import get_residual_stats

        np.random.seed(42)
        y_true = np.random.randn(1000) * 100000 + 200000
        # Unbiased predictions with random noise
        y_pred = y_true + np.random.randn(1000) * 10000

        stats = get_residual_stats(y_true, y_pred)

        # Mean residual should be close to 0 for unbiased model
        assert abs(stats['mean']) < 5000

    def test_check_residual_normality(self):
        """Test normality check for residuals."""
        from evaluation import check_residual_normality

        # Generate normal residuals
        np.random.seed(42)
        residuals = np.random.randn(100) * 10000

        result = check_residual_normality(residuals)

        assert 'is_normal' in result
        assert 'p_value' in result

    def test_check_heteroscedasticity(self):
        """Test heteroscedasticity check."""
        from evaluation import check_heteroscedasticity

        # Homoscedastic residuals
        np.random.seed(42)
        y_pred = np.array([100000, 200000, 300000, 400000, 500000])
        residuals = np.random.randn(5) * 10000

        result = check_heteroscedasticity(y_pred, residuals)

        assert 'has_heteroscedasticity' in result


class TestPriceRangeAnalysis:
    """Tests for analysis by price range."""

    def test_evaluate_by_price_range(self):
        """Test evaluation metrics by price range."""
        from evaluation import evaluate_by_price_range

        y_true = np.array([50000, 100000, 150000, 300000, 500000])
        y_pred = np.array([55000, 95000, 160000, 290000, 520000])

        result = evaluate_by_price_range(
            y_true, y_pred,
            ranges=[(0, 100000), (100000, 250000), (250000, float('inf'))]
        )

        assert len(result) == 3
        assert 'rmse' in result[0]

    def test_identify_problematic_ranges(self):
        """Test identification of price ranges with high error."""
        from evaluation import identify_problematic_ranges

        y_true = np.array([50000, 60000, 300000, 350000])
        y_pred = np.array([52000, 58000, 200000, 250000])  # Big errors for high prices

        result = identify_problematic_ranges(
            y_true, y_pred,
            ranges=[(0, 100000), (100000, float('inf'))]
        )

        # High price range should have higher error
        assert result[1]['mape'] > result[0]['mape']


class TestCompetitionMetrics:
    """Tests for Kaggle competition metrics."""

    def test_kaggle_score_rmsle(self):
        """Test Kaggle RMSLE score calculation."""
        from evaluation import calculate_kaggle_score

        y_true = np.array([100000, 200000, 300000])
        y_pred = np.array([100000, 200000, 300000])

        score = calculate_kaggle_score(y_true, y_pred)

        assert score == 0.0

    def test_kaggle_score_with_error(self):
        """Test Kaggle score with prediction errors."""
        from evaluation import calculate_kaggle_score

        y_true = np.array([100000, 200000, 300000])
        y_pred = np.array([110000, 180000, 330000])

        score = calculate_kaggle_score(y_true, y_pred)

        assert score > 0
        assert score < 1.0  # Should be reasonable


class TestModelComparison:
    """Tests for comparing multiple models."""

    def test_compare_models(self):
        """Test model comparison returns ranking."""
        from evaluation import compare_models

        model_results = {
            'xgboost': {'rmse': 20000, 'r2': 0.92},
            'lightgbm': {'rmse': 22000, 'r2': 0.90},
            'ridge': {'rmse': 25000, 'r2': 0.85}
        }

        comparison = compare_models(model_results, metric='rmse')

        assert comparison[0][0] == 'xgboost'  # Best model
        assert comparison[-1][0] == 'ridge'  # Worst model

    def test_get_best_model(self):
        """Test selection of best model."""
        from evaluation import get_best_model

        model_results = {
            'xgboost': {'rmse': 20000, 'r2': 0.92},
            'lightgbm': {'rmse': 22000, 'r2': 0.90}
        }

        best = get_best_model(model_results, metric='rmse')

        assert best == 'xgboost'


class TestVisualizationData:
    """Tests for generating visualization data."""

    def test_get_prediction_vs_actual_data(self):
        """Test data preparation for prediction vs actual plot."""
        from evaluation import get_prediction_vs_actual_data

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])

        data = get_prediction_vs_actual_data(y_true, y_pred)

        assert 'actual' in data
        assert 'predicted' in data
        assert len(data['actual']) == 3

    def test_get_residual_plot_data(self):
        """Test data preparation for residual plot."""
        from evaluation import get_residual_plot_data

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])

        data = get_residual_plot_data(y_true, y_pred)

        assert 'predicted' in data
        assert 'residuals' in data

    def test_get_learning_curve_data(self):
        """Test data for learning curve analysis."""
        from evaluation import get_learning_curve_data

        train_sizes = [100, 200, 300, 400, 500]
        train_scores = [0.95, 0.93, 0.91, 0.90, 0.89]
        test_scores = [0.70, 0.75, 0.80, 0.83, 0.85]

        data = get_learning_curve_data(train_sizes, train_scores, test_scores)

        assert 'train_sizes' in data
        assert 'train_scores' in data
        assert 'test_scores' in data
        assert data['gap'][-1] < data['gap'][0]  # Gap should decrease
