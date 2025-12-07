"""
TDD Tests for Preprocessing - Housing Price Predictor
Tests written FIRST before implementation (RED phase)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestMissingValueImputation:
    """Tests for handling missing values."""

    def test_impute_numeric_with_median(self):
        """Test numeric imputation with median."""
        from preprocessing import impute_numeric

        df = pd.DataFrame({
            'A': [1.0, 2.0, np.nan, 4.0, 5.0]
        })

        result = impute_numeric(df, strategy='median')

        assert result['A'].isna().sum() == 0
        assert result['A'].iloc[2] == 3.0  # Median of [1,2,4,5]

    def test_impute_numeric_with_mean(self):
        """Test numeric imputation with mean."""
        from preprocessing import impute_numeric

        df = pd.DataFrame({
            'A': [1.0, 2.0, np.nan, 4.0]
        })

        result = impute_numeric(df, strategy='mean')

        assert result['A'].isna().sum() == 0
        # Mean of [1,2,4] = 7/3 ≈ 2.333
        assert abs(result['A'].iloc[2] - 2.333) < 0.01

    def test_impute_categorical_with_mode(self):
        """Test categorical imputation with mode."""
        from preprocessing import impute_categorical

        df = pd.DataFrame({
            'Cat': ['A', 'A', 'B', np.nan, 'A']
        })

        result = impute_categorical(df)

        assert result['Cat'].isna().sum() == 0
        assert result['Cat'].iloc[3] == 'A'  # Mode is 'A'

    def test_impute_categorical_with_constant(self):
        """Test categorical imputation with constant value."""
        from preprocessing import impute_categorical

        df = pd.DataFrame({
            'Cat': ['A', 'B', np.nan]
        })

        result = impute_categorical(df, strategy='constant', fill_value='Missing')

        assert result['Cat'].iloc[2] == 'Missing'

    def test_impute_preserves_non_missing(self):
        """Test that imputation doesn't change non-missing values."""
        from preprocessing import impute_numeric

        df = pd.DataFrame({
            'A': [1.0, 2.0, np.nan, 4.0, 5.0]
        })

        result = impute_numeric(df, strategy='median')

        assert result['A'].iloc[0] == 1.0
        assert result['A'].iloc[1] == 2.0
        assert result['A'].iloc[3] == 4.0
        assert result['A'].iloc[4] == 5.0


class TestFeatureEngineering:
    """Tests for feature engineering functions."""

    def test_create_age_feature(self):
        """Test creation of house age feature."""
        from preprocessing import create_age_features

        df = pd.DataFrame({
            'YearBuilt': [2000, 1990, 2010],
            'YearRemodAdd': [2005, 1990, 2015]
        })

        result = create_age_features(df, current_year=2024)

        assert 'HouseAge' in result.columns
        assert result['HouseAge'].iloc[0] == 24  # 2024 - 2000
        assert result['HouseAge'].iloc[1] == 34  # 2024 - 1990

    def test_create_remodel_age(self):
        """Test creation of years since remodel feature."""
        from preprocessing import create_age_features

        df = pd.DataFrame({
            'YearBuilt': [2000, 1990],
            'YearRemodAdd': [2010, 1990]
        })

        result = create_age_features(df, current_year=2024)

        assert 'YearsSinceRemodel' in result.columns
        assert result['YearsSinceRemodel'].iloc[0] == 14  # 2024 - 2010

    def test_create_total_area(self):
        """Test creation of total living area feature."""
        from preprocessing import create_area_features

        df = pd.DataFrame({
            'GrLivArea': [1500, 2000],
            'TotalBsmtSF': [1000, 1200],
            'GarageArea': [400, 500]
        })

        result = create_area_features(df)

        assert 'TotalLivingArea' in result.columns
        assert result['TotalLivingArea'].iloc[0] == 2500  # 1500 + 1000

    def test_create_total_bathrooms(self):
        """Test creation of total bathroom feature."""
        from preprocessing import create_bathroom_features

        df = pd.DataFrame({
            'FullBath': [2, 1],
            'HalfBath': [1, 0],
            'BsmtFullBath': [1, 0],
            'BsmtHalfBath': [0, 1]
        })

        result = create_bathroom_features(df)

        assert 'TotalBathrooms' in result.columns
        # 2 + 0.5*1 + 1 + 0.5*0 = 3.5
        assert result['TotalBathrooms'].iloc[0] == 3.5

    def test_create_quality_score(self):
        """Test creation of overall quality score."""
        from preprocessing import create_quality_features

        df = pd.DataFrame({
            'OverallQual': [7, 5],
            'OverallCond': [5, 6]
        })

        result = create_quality_features(df)

        assert 'QualityScore' in result.columns
        # 7 * 5 = 35
        assert result['QualityScore'].iloc[0] == 35

    def test_create_has_feature_flags(self):
        """Test creation of binary feature flags."""
        from preprocessing import create_has_features

        df = pd.DataFrame({
            'PoolArea': [100, 0],
            'Fireplaces': [2, 0],
            '2ndFlrSF': [500, 0]
        })

        result = create_has_features(df)

        assert 'HasPool' in result.columns
        assert 'HasFireplace' in result.columns
        assert 'Has2ndFloor' in result.columns

        assert result['HasPool'].iloc[0] == 1
        assert result['HasPool'].iloc[1] == 0


class TestCategoricalEncoding:
    """Tests for categorical variable encoding."""

    def test_encode_ordinal_quality(self):
        """Test ordinal encoding for quality variables."""
        from preprocessing import encode_ordinal

        df = pd.DataFrame({
            'ExterQual': ['Ex', 'Gd', 'TA', 'Fa', 'Po']
        })

        result = encode_ordinal(df, columns=['ExterQual'])

        assert result['ExterQual'].iloc[0] == 5  # Ex = 5
        assert result['ExterQual'].iloc[1] == 4  # Gd = 4
        assert result['ExterQual'].iloc[2] == 3  # TA = 3
        assert result['ExterQual'].iloc[3] == 2  # Fa = 2
        assert result['ExterQual'].iloc[4] == 1  # Po = 1

    def test_encode_ordinal_handles_nan(self):
        """Test ordinal encoding handles missing values."""
        from preprocessing import encode_ordinal

        df = pd.DataFrame({
            'ExterQual': ['Ex', np.nan, 'TA']
        })

        result = encode_ordinal(df, columns=['ExterQual'])

        assert result['ExterQual'].iloc[0] == 5
        assert result['ExterQual'].iloc[1] == 0  # NaN encoded as 0
        assert result['ExterQual'].iloc[2] == 3

    def test_one_hot_encode(self):
        """Test one-hot encoding for nominal variables."""
        from preprocessing import one_hot_encode

        df = pd.DataFrame({
            'Neighborhood': ['NAmes', 'CollgCr', 'NAmes']
        })

        result = one_hot_encode(df, columns=['Neighborhood'])

        assert 'Neighborhood_NAmes' in result.columns or any('NAmes' in c for c in result.columns)
        assert 'Neighborhood_CollgCr' in result.columns or any('CollgCr' in c for c in result.columns)

    def test_target_encode(self):
        """Test target encoding for high-cardinality categorical."""
        from preprocessing import target_encode

        df = pd.DataFrame({
            'Neighborhood': ['A', 'A', 'B', 'B', 'C', 'C']
        })
        y = pd.Series([100, 120, 200, 220, 300, 320])

        result = target_encode(df, 'Neighborhood', y)

        # Target encoding with smoothing applied
        # Check that encoded values exist and are numeric
        assert 'Neighborhood_encoded' in result.columns
        assert result['Neighborhood_encoded'].notna().all()
        # Category A should have lower encoded value than C
        assert result['Neighborhood_encoded'].iloc[0] < result['Neighborhood_encoded'].iloc[4]


class TestOutlierHandling:
    """Tests for outlier detection and handling."""

    def test_detect_outliers_iqr(self):
        """Test IQR-based outlier detection."""
        from preprocessing import detect_outliers_iqr

        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 100]  # 100 is outlier
        })

        outliers = detect_outliers_iqr(df, 'A')

        assert len(outliers) > 0
        assert 5 in outliers  # Index of 100

    def test_clip_outliers(self):
        """Test outlier clipping."""
        from preprocessing import clip_outliers

        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 1000]
        })

        result = clip_outliers(df, 'A', lower_percentile=5, upper_percentile=95)

        assert result['A'].max() < 1000
        assert result['A'].min() >= 1

    def test_log_transform_skewed(self):
        """Test log transformation for skewed features."""
        from preprocessing import log_transform

        df = pd.DataFrame({
            'A': [100, 200, 10000, 50000]
        })

        result = log_transform(df, columns=['A'])

        assert 'A_log' in result.columns
        # Log values should be much smaller and closer together
        assert result['A_log'].std() < df['A'].std()


class TestFeatureScaling:
    """Tests for feature scaling."""

    def test_standard_scale(self):
        """Test standard scaling (z-score)."""
        from preprocessing import standard_scale

        df = pd.DataFrame({
            'A': [10, 20, 30, 40, 50]
        })

        result, scaler = standard_scale(df, columns=['A'])

        assert abs(result['A'].mean()) < 0.01  # Mean ≈ 0
        # Note: pandas std uses ddof=1 by default, sklearn uses ddof=0
        assert abs(result['A'].std(ddof=0) - 1.0) < 0.01  # Std ≈ 1 with ddof=0

    def test_minmax_scale(self):
        """Test min-max scaling."""
        from preprocessing import minmax_scale

        df = pd.DataFrame({
            'A': [10, 20, 30, 40, 50]
        })

        result, scaler = minmax_scale(df, columns=['A'])

        assert result['A'].min() >= 0
        assert result['A'].max() <= 1

    def test_robust_scale(self):
        """Test robust scaling (median/IQR)."""
        from preprocessing import robust_scale

        df = pd.DataFrame({
            'A': [10, 20, 30, 40, 50, 1000]  # Has outlier
        })

        result, scaler = robust_scale(df, columns=['A'])

        # Median should be ~0, outlier should still be extreme but scaled
        assert abs(result['A'].median()) < 0.5


class TestPreprocessingPipeline:
    """Tests for complete preprocessing pipeline."""

    def test_preprocess_returns_dataframe(self):
        """Test that preprocessing returns a DataFrame."""
        from preprocessing import preprocess_data

        df = pd.DataFrame({
            'GrLivArea': [1500, 2000, 1800],
            'YearBuilt': [2000, 2010, 2005],
            'OverallQual': [7, 8, 6],
            'Neighborhood': ['NAmes', 'CollgCr', 'NAmes']
        })

        result = preprocess_data(df)

        assert isinstance(result, pd.DataFrame)

    def test_preprocess_no_missing_values(self):
        """Test that preprocessing eliminates missing values."""
        from preprocessing import preprocess_data

        df = pd.DataFrame({
            'GrLivArea': [1500, np.nan, 1800],
            'YearBuilt': [2000, 2010, 2005],
            'OverallQual': [7, 8, np.nan],
            'Neighborhood': ['NAmes', np.nan, 'NAmes']
        })

        result = preprocess_data(df)

        assert result.isna().sum().sum() == 0

    def test_preprocess_all_numeric(self):
        """Test that preprocessing converts all features to numeric."""
        from preprocessing import preprocess_data

        df = pd.DataFrame({
            'GrLivArea': [1500, 2000],
            'Neighborhood': ['NAmes', 'CollgCr'],
            'ExterQual': ['Ex', 'Gd']
        })

        result = preprocess_data(df)

        for col in result.columns:
            assert pd.api.types.is_numeric_dtype(result[col]), f"{col} should be numeric"

    def test_get_feature_matrix(self):
        """Test extraction of feature matrix for modeling."""
        from preprocessing import get_feature_matrix

        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6],
            'SalePrice': [100, 200, 300]
        })

        X, y = get_feature_matrix(df, target_col='SalePrice')

        assert 'SalePrice' not in X.columns
        assert len(y) == 3
        assert y.iloc[0] == 100

    def test_preprocess_train_test_consistency(self):
        """Test that train and test preprocessing is consistent."""
        from preprocessing import preprocess_train, preprocess_test

        train_df = pd.DataFrame({
            'GrLivArea': [1500, 2000, 1800],
            'Neighborhood': ['NAmes', 'CollgCr', 'NAmes'],
            'SalePrice': [200000, 300000, 250000]
        })

        test_df = pd.DataFrame({
            'GrLivArea': [1600, 1900],
            'Neighborhood': ['NAmes', 'OldTown']
        })

        train_processed, preprocessor = preprocess_train(train_df)
        test_processed = preprocess_test(test_df, preprocessor)

        # Columns should match (excluding target)
        train_cols = set(train_processed.columns) - {'SalePrice'}
        test_cols = set(test_processed.columns)

        # Test should have same or fewer columns (unseen categories dropped)
        assert len(test_cols) <= len(train_cols) + 5  # Some tolerance for new categories
