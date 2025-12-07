"""
Preprocessing Module - Housing Price Predictor
Handles feature engineering, imputation, encoding, and scaling.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional, Any
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from scipy import stats


# Quality mapping for ordinal encoding
QUALITY_MAP = {
    'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1,
    np.nan: 0, None: 0, 'NA': 0
}


def impute_numeric(
    df: pd.DataFrame,
    strategy: str = 'median',
    columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Impute missing values in numeric columns.

    Args:
        df: DataFrame with missing values.
        strategy: Imputation strategy ('median', 'mean', 'most_frequent').
        columns: Specific columns to impute. If None, impute all numeric.

    Returns:
        DataFrame with imputed values.
    """
    result = df.copy()

    if columns is None:
        columns = result.select_dtypes(include=[np.number]).columns.tolist()

    if len(columns) == 0:
        return result

    imputer = SimpleImputer(strategy=strategy)
    result[columns] = imputer.fit_transform(result[columns])

    return result


def impute_categorical(
    df: pd.DataFrame,
    strategy: str = 'most_frequent',
    fill_value: str = 'Missing',
    columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Impute missing values in categorical columns.

    Args:
        df: DataFrame with missing values.
        strategy: 'most_frequent' or 'constant'.
        fill_value: Value to use if strategy is 'constant'.
        columns: Specific columns to impute. If None, impute all categorical.

    Returns:
        DataFrame with imputed values.
    """
    result = df.copy()

    if columns is None:
        columns = result.select_dtypes(include=['object', 'category']).columns.tolist()

    if len(columns) == 0:
        return result

    for col in columns:
        if result[col].isna().any():
            if strategy == 'most_frequent':
                mode_val = result[col].mode()
                if len(mode_val) > 0:
                    result[col] = result[col].fillna(mode_val[0])
                else:
                    result[col] = result[col].fillna(fill_value)
            else:
                result[col] = result[col].fillna(fill_value)

    return result


def create_age_features(df: pd.DataFrame, current_year: int = 2024) -> pd.DataFrame:
    """
    Create age-related features from year columns.

    Args:
        df: DataFrame with YearBuilt and YearRemodAdd columns.
        current_year: Reference year for age calculation.

    Returns:
        DataFrame with added age features.
    """
    result = df.copy()

    if 'YearBuilt' in result.columns:
        result['HouseAge'] = current_year - result['YearBuilt']

    if 'YearRemodAdd' in result.columns:
        result['YearsSinceRemodel'] = current_year - result['YearRemodAdd']

    if 'YearBuilt' in result.columns and 'YearRemodAdd' in result.columns:
        result['WasRemodeled'] = (result['YearRemodAdd'] != result['YearBuilt']).astype(int)

    if 'GarageYrBlt' in result.columns:
        result['GarageAge'] = current_year - result['GarageYrBlt'].fillna(current_year)

    return result


def create_area_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create area-related features.

    Args:
        df: DataFrame with area columns.

    Returns:
        DataFrame with added area features.
    """
    result = df.copy()

    # Total living area (above grade + basement)
    if 'GrLivArea' in result.columns and 'TotalBsmtSF' in result.columns:
        result['TotalLivingArea'] = result['GrLivArea'] + result['TotalBsmtSF'].fillna(0)

    # Total porch area
    porch_cols = ['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
    existing_porch = [c for c in porch_cols if c in result.columns]
    if existing_porch:
        result['TotalPorchArea'] = result[existing_porch].sum(axis=1)

    # Total outdoor area
    if 'WoodDeckSF' in result.columns and 'TotalPorchArea' in result.columns:
        result['TotalOutdoorArea'] = result['WoodDeckSF'] + result['TotalPorchArea']

    return result


def create_bathroom_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create bathroom-related features.

    Args:
        df: DataFrame with bathroom columns.

    Returns:
        DataFrame with TotalBathrooms feature.
    """
    result = df.copy()

    bath_cols = {
        'FullBath': 1.0,
        'HalfBath': 0.5,
        'BsmtFullBath': 1.0,
        'BsmtHalfBath': 0.5
    }

    total = 0
    for col, weight in bath_cols.items():
        if col in result.columns:
            total = total + result[col].fillna(0) * weight

    result['TotalBathrooms'] = total

    return result


def create_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create quality-related features.

    Args:
        df: DataFrame with quality columns.

    Returns:
        DataFrame with quality score features.
    """
    result = df.copy()

    if 'OverallQual' in result.columns and 'OverallCond' in result.columns:
        result['QualityScore'] = result['OverallQual'] * result['OverallCond']

    return result


def create_has_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary has/doesn't have features.

    Args:
        df: DataFrame with various features.

    Returns:
        DataFrame with binary indicator features.
    """
    result = df.copy()

    # Has pool
    if 'PoolArea' in result.columns:
        result['HasPool'] = (result['PoolArea'] > 0).astype(int)

    # Has fireplace
    if 'Fireplaces' in result.columns:
        result['HasFireplace'] = (result['Fireplaces'] > 0).astype(int)

    # Has 2nd floor
    if '2ndFlrSF' in result.columns:
        result['Has2ndFloor'] = (result['2ndFlrSF'] > 0).astype(int)

    # Has garage
    if 'GarageArea' in result.columns:
        result['HasGarage'] = (result['GarageArea'] > 0).astype(int)

    # Has basement
    if 'TotalBsmtSF' in result.columns:
        result['HasBasement'] = (result['TotalBsmtSF'] > 0).astype(int)

    return result


def encode_ordinal(
    df: pd.DataFrame,
    columns: List[str],
    mapping: Optional[Dict] = None
) -> pd.DataFrame:
    """
    Encode ordinal categorical variables.

    Args:
        df: DataFrame with categorical columns.
        columns: Columns to encode.
        mapping: Custom mapping dict. Uses QUALITY_MAP if None.

    Returns:
        DataFrame with encoded columns.
    """
    result = df.copy()

    if mapping is None:
        mapping = QUALITY_MAP

    for col in columns:
        if col in result.columns:
            result[col] = result[col].map(lambda x: mapping.get(x, 0) if pd.notna(x) else 0)

    return result


def one_hot_encode(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = False
) -> pd.DataFrame:
    """
    One-hot encode nominal categorical variables.

    Args:
        df: DataFrame with categorical columns.
        columns: Columns to encode.
        drop_first: Whether to drop first category.

    Returns:
        DataFrame with one-hot encoded columns.
    """
    result = df.copy()

    for col in columns:
        if col in result.columns:
            dummies = pd.get_dummies(result[col], prefix=col, drop_first=drop_first)
            result = pd.concat([result.drop(col, axis=1), dummies], axis=1)

    return result


def target_encode(
    df: pd.DataFrame,
    column: str,
    target: pd.Series,
    smoothing: float = 1.0
) -> pd.DataFrame:
    """
    Target encode a categorical variable.

    Args:
        df: DataFrame with categorical column.
        column: Column to encode.
        target: Target variable for encoding.
        smoothing: Smoothing factor.

    Returns:
        DataFrame with target-encoded column.
    """
    result = df.copy()

    global_mean = target.mean()
    agg = pd.DataFrame({'mean': target.groupby(df[column]).mean(),
                        'count': target.groupby(df[column]).count()})

    # Smoothing formula
    smoothed = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)

    result[f'{column}_encoded'] = df[column].map(smoothed)

    return result


def detect_outliers_iqr(df: pd.DataFrame, column: str, multiplier: float = 1.5) -> List[int]:
    """
    Detect outliers using IQR method.

    Args:
        df: DataFrame to analyze.
        column: Column to check for outliers.
        multiplier: IQR multiplier for bounds.

    Returns:
        List of indices with outlier values.
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR

    outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)

    return df[outlier_mask].index.tolist()


def clip_outliers(
    df: pd.DataFrame,
    column: str,
    lower_percentile: float = 5,
    upper_percentile: float = 95
) -> pd.DataFrame:
    """
    Clip outliers to percentile bounds.

    Args:
        df: DataFrame with outliers.
        column: Column to clip.
        lower_percentile: Lower percentile for clipping.
        upper_percentile: Upper percentile for clipping.

    Returns:
        DataFrame with clipped values.
    """
    result = df.copy()

    lower = result[column].quantile(lower_percentile / 100)
    upper = result[column].quantile(upper_percentile / 100)

    result[column] = result[column].clip(lower, upper)

    return result


def log_transform(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Apply log transformation to skewed features.

    Args:
        df: DataFrame with skewed features.
        columns: Columns to transform.

    Returns:
        DataFrame with log-transformed columns added.
    """
    result = df.copy()

    for col in columns:
        if col in result.columns:
            # Use log1p to handle zeros
            result[f'{col}_log'] = np.log1p(result[col].clip(lower=0))

    return result


def standard_scale(
    df: pd.DataFrame,
    columns: List[str]
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Apply standard scaling (z-score normalization).

    Args:
        df: DataFrame to scale.
        columns: Columns to scale.

    Returns:
        Tuple of (scaled DataFrame, fitted scaler).
    """
    result = df.copy()
    scaler = StandardScaler()

    existing_cols = [c for c in columns if c in result.columns]
    if existing_cols:
        result[existing_cols] = scaler.fit_transform(result[existing_cols])

    return result, scaler


def minmax_scale(
    df: pd.DataFrame,
    columns: List[str]
) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """
    Apply min-max scaling to [0, 1] range.

    Args:
        df: DataFrame to scale.
        columns: Columns to scale.

    Returns:
        Tuple of (scaled DataFrame, fitted scaler).
    """
    result = df.copy()
    scaler = MinMaxScaler()

    existing_cols = [c for c in columns if c in result.columns]
    if existing_cols:
        result[existing_cols] = scaler.fit_transform(result[existing_cols])

    return result, scaler


def robust_scale(
    df: pd.DataFrame,
    columns: List[str]
) -> Tuple[pd.DataFrame, RobustScaler]:
    """
    Apply robust scaling using median and IQR.

    Args:
        df: DataFrame to scale.
        columns: Columns to scale.

    Returns:
        Tuple of (scaled DataFrame, fitted scaler).
    """
    result = df.copy()
    scaler = RobustScaler()

    existing_cols = [c for c in columns if c in result.columns]
    if existing_cols:
        result[existing_cols] = scaler.fit_transform(result[existing_cols])

    return result, scaler


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply complete preprocessing pipeline.

    Args:
        df: Raw DataFrame.

    Returns:
        Preprocessed DataFrame with all numeric features.
    """
    result = df.copy()

    # Drop ID column if present
    if 'Id' in result.columns:
        result = result.drop('Id', axis=1)

    # Impute numeric columns
    numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
    if 'SalePrice' in numeric_cols:
        numeric_cols.remove('SalePrice')
    result = impute_numeric(result, columns=numeric_cols)

    # Impute categorical columns
    cat_cols = result.select_dtypes(include=['object']).columns.tolist()
    result = impute_categorical(result, fill_value='Missing', columns=cat_cols)

    # Create features
    result = create_age_features(result)
    result = create_area_features(result)
    result = create_bathroom_features(result)
    result = create_quality_features(result)
    result = create_has_features(result)

    # Encode ordinal quality columns
    quality_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
                    'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']
    existing_quality = [c for c in quality_cols if c in result.columns]
    result = encode_ordinal(result, existing_quality)

    # One-hot encode remaining categorical columns
    remaining_cat = result.select_dtypes(include=['object']).columns.tolist()
    result = one_hot_encode(result, remaining_cat)

    return result


def get_feature_matrix(
    df: pd.DataFrame,
    target_col: str = 'SalePrice'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix and target from DataFrame.

    Args:
        df: DataFrame with features and target.
        target_col: Name of target column.

    Returns:
        Tuple of (X features, y target).
    """
    if target_col in df.columns:
        X = df.drop(target_col, axis=1)
        y = df[target_col]
    else:
        X = df
        y = None

    return X, y


class Preprocessor:
    """Preprocessing transformer that can be fitted and applied."""

    def __init__(self):
        self.numeric_cols = None
        self.categorical_cols = None
        self.feature_names = None
        self.imputer_numeric = None
        self.imputer_categorical = None

    def fit(self, df: pd.DataFrame) -> 'Preprocessor':
        """Fit preprocessor on training data."""
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

        if 'SalePrice' in self.numeric_cols:
            self.numeric_cols.remove('SalePrice')

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted parameters."""
        result = preprocess_data(df)
        self.feature_names = result.columns.tolist()
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)


def preprocess_train(df: pd.DataFrame) -> Tuple[pd.DataFrame, Preprocessor]:
    """
    Preprocess training data and return fitted preprocessor.

    Args:
        df: Training DataFrame.

    Returns:
        Tuple of (processed DataFrame, fitted Preprocessor).
    """
    preprocessor = Preprocessor()
    processed = preprocessor.fit_transform(df)

    return processed, preprocessor


def preprocess_test(df: pd.DataFrame, preprocessor: Preprocessor) -> pd.DataFrame:
    """
    Preprocess test data using fitted preprocessor.

    Args:
        df: Test DataFrame.
        preprocessor: Fitted Preprocessor from training.

    Returns:
        Processed DataFrame with consistent features.
    """
    result = preprocessor.transform(df)

    # Ensure same columns as training (add missing, remove extra)
    if preprocessor.feature_names is not None:
        # Add missing columns with zeros
        for col in preprocessor.feature_names:
            if col not in result.columns and col != 'SalePrice':
                result[col] = 0

        # Keep only expected columns
        keep_cols = [c for c in preprocessor.feature_names if c in result.columns and c != 'SalePrice']
        result = result[keep_cols]

    return result
