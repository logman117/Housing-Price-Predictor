"""
Data Loading Module - Housing Price Predictor
Handles loading, validation, and splitting of housing data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import train_test_split


# Get data directory path
DATA_DIR = Path(__file__).parent.parent / "data"


def load_train_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load training data from CSV file.

    Args:
        filepath: Optional path to CSV file. Uses default if not provided.

    Returns:
        DataFrame with training data including SalePrice target.
    """
    if filepath is None:
        filepath = DATA_DIR / "train.csv"

    return pd.read_csv(filepath)


def load_test_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load test data from CSV file (for Kaggle submission).

    Args:
        filepath: Optional path to CSV file. Uses default if not provided.

    Returns:
        DataFrame with test data (no SalePrice column).
    """
    if filepath is None:
        filepath = DATA_DIR / "test.csv"

    return pd.read_csv(filepath)


def validate_data(df: pd.DataFrame) -> Dict:
    """
    Validate dataset and return comprehensive report.

    Args:
        df: DataFrame to validate.

    Returns:
        Dictionary with validation report including:
        - n_samples: Number of rows
        - n_features: Number of columns
        - missing_values: Dict of columns with missing counts
        - numeric_columns: List of numeric column names
        - categorical_columns: List of categorical column names
    """
    report = {
        'n_samples': len(df),
        'n_features': len(df.columns),
        'missing_values': {},
        'numeric_columns': [],
        'categorical_columns': []
    }

    # Count missing values
    missing = df.isnull().sum()
    report['missing_values'] = {col: count for col, count in missing.items() if count > 0}

    # Identify column types
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            report['numeric_columns'].append(col)
        else:
            report['categorical_columns'].append(col)

    return report


def get_feature_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Separate numeric and categorical feature names.

    Args:
        df: DataFrame to analyze.

    Returns:
        Tuple of (numeric_columns, categorical_columns).
    """
    numeric_cols = []
    categorical_cols = []

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not isinstance(df[col].dtype, pd.CategoricalDtype):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: Optional[int] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and validation sets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Proportion for validation set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_val, y_train, y_val).
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_missing_columns(df: pd.DataFrame) -> List[str]:
    """
    Get list of columns with missing values.

    Args:
        df: DataFrame to check.

    Returns:
        List of column names with at least one missing value.
    """
    missing = df.isnull().sum()
    return [col for col in missing.index if missing[col] > 0]


def get_missing_percentages(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate percentage of missing values per column.

    Args:
        df: DataFrame to analyze.

    Returns:
        Dictionary mapping column names to missing percentages.
    """
    total = len(df)
    missing = df.isnull().sum()

    return {col: (count / total) * 100 for col, count in missing.items() if count > 0}


def get_high_missing_columns(df: pd.DataFrame, threshold: float = 50.0) -> List[str]:
    """
    Get columns with missing percentage above threshold.

    Args:
        df: DataFrame to analyze.
        threshold: Percentage threshold (default 50%).

    Returns:
        List of column names with high missing percentages.
    """
    percentages = get_missing_percentages(df)
    return [col for col, pct in percentages.items() if pct >= threshold]


def get_data_summary(df: pd.DataFrame) -> Dict:
    """
    Get comprehensive summary of dataset.

    Args:
        df: DataFrame to summarize.

    Returns:
        Dictionary with summary statistics.
    """
    numeric_cols, categorical_cols = get_feature_types(df)

    return {
        'shape': df.shape,
        'numeric_features': len(numeric_cols),
        'categorical_features': len(categorical_cols),
        'total_missing': df.isnull().sum().sum(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024)
    }
