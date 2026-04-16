"""
Preprocessing Module
Handles feature scaling and data preparation for ML models.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple


def normalize_features(X: np.ndarray, method: str = 'standard') -> Tuple[np.ndarray, object]:
    """
    Normalize feature data using specified method.

    Args:
        X: Feature array of shape (n_samples, n_features)
        method: 'standard' for StandardScaler, 'minmax' for MinMaxScaler

    Returns:
        Tuple of (normalized array, fitted scaler object)
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    X_normalized = scaler.fit_transform(X)
    return X_normalized, scaler


def inverse_normalize(X_normalized: np.ndarray, scaler: object) -> np.ndarray:
    """
    Inverse transform normalized data back to original scale.

    Args:
        X_normalized: Normalized array
        scaler: Fitted scaler object

    Returns:
        Array in original scale
    """
    return scaler.inverse_transform(X_normalized)


def prepare_features(df, feature_cols: list, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare feature matrix X and target vector y from DataFrame.

    Args:
        df: Input DataFrame
        feature_cols: List of feature column names
        target_col: Name of target column (encoded version)

    Returns:
        Tuple of (X, y) numpy arrays
    """
    X = df[feature_cols].values
    y = df[target_col].values
    return X, y


def add_anomaly_score_column(df: pd.DataFrame, anomaly_scores: np.ndarray) -> pd.DataFrame:
    """
    Add anomaly score column to DataFrame.

    Args:
        df: Input DataFrame
        anomaly_scores: Array of anomaly scores

    Returns:
        DataFrame with added anomaly score column
    """
    df_result = df.copy()
    df_result['anomaly_score'] = anomaly_scores
    return df_result


def add_anomaly_label_column(df: pd.DataFrame, anomaly_labels: np.ndarray) -> pd.DataFrame:
    """
    Add anomaly label column to DataFrame.

    Args:
        df: Input DataFrame
        anomaly_labels: Array of anomaly labels (-1 for anomaly, 1 for normal)

    Returns:
        DataFrame with added anomaly label column
    """
    df_result = df.copy()
    df_result['is_anomaly'] = anomaly_labels
    return df_result
