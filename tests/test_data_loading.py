"""
TDD Tests for Data Loading - Housing Price Predictor
Tests written FIRST before implementation (RED phase)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDataLoading:
    """Tests for loading and validating housing data."""

    def test_load_train_data_returns_dataframe(self):
        """Test that load_train_data returns a pandas DataFrame."""
        from data_loader import load_train_data

        df = load_train_data()
        assert isinstance(df, pd.DataFrame)

    def test_load_train_data_has_correct_shape(self):
        """Test training data has expected number of samples and features."""
        from data_loader import load_train_data

        df = load_train_data()
        assert df.shape[0] == 1460, "Should have 1460 training samples"
        assert df.shape[1] == 81, "Should have 81 columns (80 features + target)"

    def test_load_train_data_has_target_column(self):
        """Test that SalePrice target column exists."""
        from data_loader import load_train_data

        df = load_train_data()
        assert 'SalePrice' in df.columns

    def test_load_train_data_target_is_numeric(self):
        """Test that target column is numeric."""
        from data_loader import load_train_data

        df = load_train_data()
        assert pd.api.types.is_numeric_dtype(df['SalePrice'])

    def test_load_train_data_target_range(self):
        """Test that SalePrice is within reasonable range."""
        from data_loader import load_train_data

        df = load_train_data()
        assert df['SalePrice'].min() > 0, "Prices should be positive"
        assert df['SalePrice'].max() < 1_000_000, "Max price should be reasonable"

    def test_load_test_data_returns_dataframe(self):
        """Test that load_test_data returns a pandas DataFrame."""
        from data_loader import load_test_data

        df = load_test_data()
        assert isinstance(df, pd.DataFrame)

    def test_load_test_data_has_no_target(self):
        """Test that test data does not have SalePrice column."""
        from data_loader import load_test_data

        df = load_test_data()
        assert 'SalePrice' not in df.columns

    def test_load_test_data_has_id_column(self):
        """Test that test data has Id column for submission."""
        from data_loader import load_test_data

        df = load_test_data()
        assert 'Id' in df.columns


class TestDataValidation:
    """Tests for data validation functions."""

    def test_validate_data_returns_report(self):
        """Test that validation returns a report dictionary."""
        from data_loader import load_train_data, validate_data

        df = load_train_data()
        report = validate_data(df)

        assert isinstance(report, dict)
        assert 'n_samples' in report
        assert 'n_features' in report
        assert 'missing_values' in report

    def test_validate_data_counts_missing(self):
        """Test that missing value counts are correct."""
        from data_loader import validate_data

        # Create sample data with known missing values
        df = pd.DataFrame({
            'A': [1, 2, np.nan, 4],
            'B': [np.nan, np.nan, 3, 4],
            'C': [1, 2, 3, 4]
        })

        report = validate_data(df)
        assert report['missing_values']['A'] == 1
        assert report['missing_values']['B'] == 2
        assert 'C' not in report['missing_values'] or report['missing_values'].get('C', 0) == 0

    def test_validate_data_identifies_dtypes(self):
        """Test that data types are identified correctly."""
        from data_loader import validate_data

        df = pd.DataFrame({
            'numeric': [1, 2, 3],
            'categorical': ['a', 'b', 'c']
        })

        report = validate_data(df)
        assert 'numeric_columns' in report
        assert 'categorical_columns' in report

    def test_get_feature_types(self):
        """Test separation of numeric and categorical features."""
        from data_loader import get_feature_types

        df = pd.DataFrame({
            'num1': [1.0, 2.0, 3.0],
            'num2': [4, 5, 6],
            'cat1': ['a', 'b', 'c'],
            'cat2': pd.Categorical(['x', 'y', 'z'])
        })

        numeric, categorical = get_feature_types(df)

        assert 'num1' in numeric
        assert 'num2' in numeric
        assert 'cat1' in categorical
        assert 'cat2' in categorical


class TestDataSplitting:
    """Tests for train/validation splitting."""

    def test_split_data_returns_four_arrays(self):
        """Test that split returns X_train, X_val, y_train, y_val."""
        from data_loader import load_train_data, split_data

        df = load_train_data()
        X = df.drop('SalePrice', axis=1)
        y = df['SalePrice']

        result = split_data(X, y)

        assert len(result) == 4
        X_train, X_val, y_train, y_val = result
        assert len(X_train) > 0
        assert len(X_val) > 0

    def test_split_data_preserves_total_samples(self):
        """Test that split doesn't lose any samples."""
        from data_loader import load_train_data, split_data

        df = load_train_data()
        X = df.drop('SalePrice', axis=1)
        y = df['SalePrice']

        X_train, X_val, y_train, y_val = split_data(X, y, test_size=0.2)

        total = len(X_train) + len(X_val)
        assert total == len(X)

    def test_split_data_respects_test_size(self):
        """Test that split respects the test_size parameter."""
        from data_loader import load_train_data, split_data

        df = load_train_data()
        X = df.drop('SalePrice', axis=1)
        y = df['SalePrice']

        X_train, X_val, y_train, y_val = split_data(X, y, test_size=0.2)

        val_ratio = len(X_val) / len(X)
        assert 0.15 <= val_ratio <= 0.25, f"Validation ratio {val_ratio} should be ~0.2"

    def test_split_data_is_reproducible(self):
        """Test that split is reproducible with random_state."""
        from data_loader import load_train_data, split_data

        df = load_train_data()
        X = df.drop('SalePrice', axis=1)
        y = df['SalePrice']

        X_train1, X_val1, _, _ = split_data(X, y, random_state=42)
        X_train2, X_val2, _, _ = split_data(X, y, random_state=42)

        pd.testing.assert_frame_equal(X_train1, X_train2)
        pd.testing.assert_frame_equal(X_val1, X_val2)

    def test_split_data_different_without_seed(self):
        """Test that splits are different without random_state."""
        from data_loader import load_train_data, split_data

        df = load_train_data()
        X = df.drop('SalePrice', axis=1)
        y = df['SalePrice']

        X_train1, _, _, _ = split_data(X, y, random_state=42)
        X_train2, _, _, _ = split_data(X, y, random_state=123)

        # Different seeds should give different splits
        assert not X_train1.equals(X_train2)


class TestMissingValueAnalysis:
    """Tests for missing value analysis."""

    def test_get_missing_columns(self):
        """Test identification of columns with missing values."""
        from data_loader import get_missing_columns

        df = pd.DataFrame({
            'A': [1, 2, np.nan],
            'B': [1, 2, 3],
            'C': [np.nan, np.nan, 3]
        })

        missing_cols = get_missing_columns(df)

        assert 'A' in missing_cols
        assert 'C' in missing_cols
        assert 'B' not in missing_cols

    def test_get_missing_percentages(self):
        """Test calculation of missing value percentages."""
        from data_loader import get_missing_percentages

        df = pd.DataFrame({
            'A': [1, np.nan, np.nan, np.nan],  # 75% missing
            'B': [1, 2, 3, 4],  # 0% missing
            'C': [np.nan, np.nan, 3, 4]  # 50% missing
        })

        pct = get_missing_percentages(df)

        assert abs(pct['A'] - 75.0) < 0.01
        assert abs(pct.get('C', 0) - 50.0) < 0.01

    def test_get_high_missing_columns(self):
        """Test filtering columns with high missing percentages."""
        from data_loader import get_high_missing_columns

        df = pd.DataFrame({
            'A': [1, np.nan, np.nan, np.nan],  # 75% missing
            'B': [1, 2, 3, 4],  # 0% missing
            'C': [np.nan, 2, 3, 4]  # 25% missing
        })

        high_missing = get_high_missing_columns(df, threshold=50.0)

        assert 'A' in high_missing
        assert 'B' not in high_missing
        assert 'C' not in high_missing
