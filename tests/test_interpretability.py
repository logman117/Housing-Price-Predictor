"""
TDD Tests for Interpretability - Housing Price Predictor
Tests written FIRST before implementation (RED phase)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestSHAPExplainer:
    """Tests for SHAP-based model interpretability."""

    def test_create_shap_explainer(self):
        """Test SHAP explainer creation for tree models."""
        from interpretability import create_shap_explainer
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        explainer = create_shap_explainer(model.model, X)

        assert explainer is not None

    def test_calculate_shap_values(self):
        """Test SHAP value calculation."""
        from interpretability import calculate_shap_values
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        shap_values = calculate_shap_values(model.model, X)

        assert shap_values.shape == X.shape

    def test_shap_values_sum_to_prediction(self):
        """Test that SHAP values sum to prediction - model base value."""
        from interpretability import calculate_shap_values, get_shap_base_value
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(20, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(20) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        shap_values = calculate_shap_values(model.model, X)
        base_value = get_shap_base_value(model.model, X)
        predictions = model.predict(X)

        # For first sample: base_value + sum(shap_values) ≈ prediction
        shap_sum = shap_values[0].sum() + base_value
        assert abs(shap_sum - predictions[0]) < 1000  # Tolerance for numerical precision


class TestFeatureImportance:
    """Tests for feature importance analysis."""

    def test_get_shap_feature_importance(self):
        """Test global feature importance from SHAP."""
        from interpretability import get_shap_feature_importance
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame({
            'important': np.arange(50) + np.random.randn(50) * 5,
            'medium': np.random.randn(50) * 20,
            'noise': np.random.randn(50) * 100
        })
        y = pd.Series(X['important'] * 1000 + X['medium'] * 100)

        model = HousingRegressor(model_type='xgboost', n_estimators=20)
        model.fit(X, y)

        importance = get_shap_feature_importance(model.model, X)

        assert isinstance(importance, dict)
        assert len(importance) == 3
        # Important feature should have highest importance
        assert importance['important'] >= importance['noise']

    def test_get_top_features(self):
        """Test getting top N most important features."""
        from interpretability import get_top_features
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 5), columns=[f'f{i}' for i in range(5)])
        y = pd.Series(X['f0'] * 1000 + np.random.randn(50) * 100)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        top_features = get_top_features(model.model, X, n=3)

        assert len(top_features) == 3
        assert isinstance(top_features, list)

    def test_compare_feature_importance_methods(self):
        """Test comparison of different importance methods."""
        from interpretability import compare_importance_methods
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        comparison = compare_importance_methods(model.model, X, y)

        assert 'shap' in comparison
        assert 'gain' in comparison or 'native' in comparison


class TestLocalExplanations:
    """Tests for individual prediction explanations."""

    def test_explain_single_prediction(self):
        """Test explanation for single prediction."""
        from interpretability import explain_prediction
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        explanation = explain_prediction(model.model, X, X.iloc[0:1])

        assert 'prediction' in explanation
        assert 'feature_contributions' in explanation
        assert 'base_value' in explanation

    def test_get_force_plot_data(self):
        """Test data extraction for force plot."""
        from interpretability import get_force_plot_data
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        plot_data = get_force_plot_data(model.model, X, idx=0)

        assert 'base_value' in plot_data
        assert 'shap_values' in plot_data
        assert 'feature_names' in plot_data
        assert 'feature_values' in plot_data

    def test_get_waterfall_data(self):
        """Test data for waterfall plot."""
        from interpretability import get_waterfall_data
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        waterfall = get_waterfall_data(model.model, X, idx=0)

        assert 'features' in waterfall
        assert 'values' in waterfall
        assert 'cumulative' in waterfall


class TestFeatureInteractions:
    """Tests for feature interaction analysis."""

    def test_get_shap_interactions(self):
        """Test SHAP interaction value calculation."""
        from interpretability import get_shap_interactions
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(30, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * X['b'] * 1000 + 200000)  # Interaction between a and b

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        interactions = get_shap_interactions(model.model, X)

        assert interactions is not None
        # Shape should be (n_samples, n_features, n_features)
        assert len(interactions.shape) == 3

    def test_get_top_interactions(self):
        """Test identification of top feature interactions."""
        from interpretability import get_top_interactions
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(30, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * X['b'] * 1000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        top_interactions = get_top_interactions(model.model, X, n=3)

        assert len(top_interactions) <= 3
        assert all(len(pair) == 2 for pair, _ in top_interactions)


class TestDependencePlots:
    """Tests for SHAP dependence plot data."""

    def test_get_dependence_data(self):
        """Test data extraction for dependence plot."""
        from interpretability import get_dependence_data
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * 10000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        data = get_dependence_data(model.model, X, feature='a')

        assert 'feature_values' in data
        assert 'shap_values' in data
        assert len(data['feature_values']) == len(X)

    def test_get_dependence_with_interaction(self):
        """Test dependence data with interaction feature."""
        from interpretability import get_dependence_data
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * X['b'] * 1000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        data = get_dependence_data(model.model, X, feature='a', interaction_feature='b')

        assert 'interaction_values' in data


class TestSHAPConsistency:
    """Tests for SHAP value consistency (overfitting detection)."""

    def test_shap_consistency_across_folds(self):
        """Test SHAP importance consistency across CV folds."""
        from interpretability import check_shap_consistency
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * 10000 + 200000 + np.random.randn(100) * 5000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)

        consistency = check_shap_consistency(model, X, y, cv=3)

        assert 'is_consistent' in consistency
        assert 'importance_variance' in consistency

    def test_compare_train_test_shap(self):
        """Test SHAP value comparison between train and test."""
        from interpretability import compare_train_test_shap
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 3), columns=['a', 'b', 'c'])
        y = pd.Series(X['a'] * 10000 + 200000)

        X_train, X_test = X[:80], X[80:]
        y_train = y[:80]

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X_train, y_train)

        comparison = compare_train_test_shap(model.model, X_train, X_test)

        assert 'correlation' in comparison
        assert 'is_similar' in comparison


class TestPermutationImportance:
    """Tests for permutation importance (model-agnostic)."""

    def test_calculate_permutation_importance(self):
        """Test permutation importance calculation."""
        from interpretability import calculate_permutation_importance
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame({
            'important': np.arange(50) + np.random.randn(50) * 2,
            'noise': np.random.randn(50) * 100
        })
        y = pd.Series(X['important'] * 1000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        importance = calculate_permutation_importance(model, X, y)

        assert 'important' in importance
        assert 'noise' in importance
        # Important feature should have higher permutation importance
        assert importance['important'] > importance['noise']

    def test_permutation_importance_with_std(self):
        """Test permutation importance returns standard deviations."""
        from interpretability import calculate_permutation_importance
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        importance = calculate_permutation_importance(model, X, y, return_std=True)

        assert 'mean' in importance or isinstance(list(importance.values())[0], tuple)


class TestSHAPVisualizationData:
    """Tests for SHAP visualization data preparation."""

    def test_get_summary_plot_data(self):
        """Test data for SHAP summary plot."""
        from interpretability import get_summary_plot_data
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        data = get_summary_plot_data(model.model, X)

        assert 'shap_values' in data
        assert 'feature_names' in data
        assert 'feature_values' in data

    def test_get_bar_plot_data(self):
        """Test data for SHAP bar plot."""
        from interpretability import get_bar_plot_data
        from model import HousingRegressor

        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(50, 3), columns=['a', 'b', 'c'])
        y = pd.Series(np.random.randn(50) * 50000 + 200000)

        model = HousingRegressor(model_type='xgboost', n_estimators=10)
        model.fit(X, y)

        data = get_bar_plot_data(model.model, X)

        assert 'features' in data
        assert 'importance' in data
        assert len(data['features']) == 3
