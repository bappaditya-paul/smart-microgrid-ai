"""
Data Loader Module
Handles loading and initial cleaning of the smart grid dataset.
"""

import pandas as pd
import os


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load the smart grid dataset from CSV file.

    Args:
        file_path: Path to the CSV file

    Returns:
        DataFrame with loaded data
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    df = pd.read_csv(file_path)
    print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    - Numeric columns: fill with median
    - Categorical columns: fill with mode

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with missing values handled
    """
    df_clean = df.copy()

    # Handle numeric columns
    numeric_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"Filled missing values in '{col}' with median: {median_val:.2f}")

    # Handle categorical columns
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            print(f"Filled missing values in '{col}' with mode: {mode_val}")

    return df_clean


def get_feature_columns(df: pd.DataFrame) -> tuple:
    """
    Separate feature columns from target and metadata columns.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (feature_cols, target_col, metadata_cols)
    """
    # Target column for stability prediction
    target_col = 'Grid Stability'

    # Columns to exclude from features
    exclude_cols = ['Grid Stability', 'Fault Type', 'Weather Conditions - Temperature (°C)',
                    'Weather Conditions - Wind Speed (km/h)', 'Weather Conditions - Humidity (%)',
                    'Weather Conditions - Precipitation (mm)']

    # Feature columns (numeric only for ML models)
    feature_cols = [col for col in df.select_dtypes(include=['float64', 'int64']).columns
                    if col not in exclude_cols and col != target_col]

    # Metadata columns for analysis
    metadata_cols = ['Fault Type', 'Weather Conditions - Temperature (°C)',
                     'Weather Conditions - Wind Speed (km/h)', 'Weather Conditions - Humidity (%)',
                     'Weather Conditions - Precipitation (mm)']

    return feature_cols, target_col, metadata_cols


def encode_target(df: pd.DataFrame, target_col: str) -> tuple:
    """
    Encode the target column to numeric values.
    Handles both numeric (0, 1) and text ('Low', 'Medium', 'High') labels.

    Args:
        df: Input DataFrame
        target_col: Name of target column

    Returns:
        Tuple of (DataFrame with encoded target, encoding mapping)
    """
    df_encoded = df.copy()

    # Check if target is already numeric
    if df_encoded[target_col].dtype in ['int64', 'float64']:
        # Already numeric - create text labels for display
        # Assuming 0 = Low/Unstable, 1 = High/Stable (binary)
        # Or 0 = Low, 1 = Medium, 2 = High (multi-class)
        unique_vals = sorted(df_encoded[target_col].unique())

        if len(unique_vals) == 2:
            # Binary classification
            stability_mapping = {0: 'Low', 1: 'High'}
            reverse_mapping = {'Low': 0, 'High': 1}
        elif len(unique_vals) == 3:
            # Multi-class
            stability_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}
            reverse_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        else:
            # Default mapping
            stability_mapping = {v: f'Class_{v}' for v in unique_vals}
            reverse_mapping = {f'Class_{v}': v for v in unique_vals}

        df_encoded[f'{target_col}_text'] = df_encoded[target_col].map(stability_mapping)
        df_encoded[f'{target_col}_encoded'] = df_encoded[target_col]

    else:
        # Text labels - convert to numeric
        stability_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        df_encoded[f'{target_col}_encoded'] = df_encoded[target_col].map(stability_mapping)

    return df_encoded, stability_mapping
