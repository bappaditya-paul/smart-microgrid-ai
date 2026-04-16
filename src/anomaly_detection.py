"""
Anomaly Detection Module
Implements Isolation Forest for detecting anomalies in smart grid data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib


def train_isolation_forest(X: np.ndarray, contamination: float = 0.1,
                           random_state: int = 42) -> IsolationForest:
    """
    Train an Isolation Forest model for anomaly detection.

    Args:
        X: Feature array of shape (n_samples, n_features)
        contamination: Expected proportion of anomalies (0 to 0.5)
        random_state: Random seed for reproducibility

    Returns:
        Fitted IsolationForest model
    """
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X)
    print(f"Trained Isolation Forest with {len(X)} samples")
    return model


def detect_anomalies(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Predict anomaly labels for data.

    Args:
        model: Fitted IsolationForest model
        X: Feature array

    Returns:
        Array of labels: -1 for anomaly, 1 for normal
    """
    predictions = model.predict(X)
    return predictions


def get_anomaly_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Get anomaly scores for data (lower score = more anomalous).

    Args:
        model: Fitted IsolationForest model
        X: Feature array

    Returns:
        Array of anomaly scores
    """
    scores = model.decision_function(X)
    return scores


def label_anomalies(df: pd.DataFrame, anomaly_labels: np.ndarray) -> pd.DataFrame:
    """
    Add human-readable anomaly labels to DataFrame.

    Args:
        df: Input DataFrame
        anomaly_labels: Array of -1 (anomaly) or 1 (normal)

    Returns:
        DataFrame with 'anomaly_label' column ('Anomaly' or 'Normal')
    """
    df_result = df.copy()
    df_result['anomaly_label'] = np.where(anomaly_labels == -1, 'Anomaly', 'Normal')
    return df_result


def detect_anomalies_dataframe(df: pd.DataFrame, feature_columns: list = None,
                               contamination: float = 0.1,
                               random_state: int = 42) -> tuple:
    """
    Detect anomalies in a DataFrame using Isolation Forest.
    
    Args:
        df: Input DataFrame with features
        feature_columns: List of column names to use for anomaly detection.
                        If None, uses all numeric columns
        contamination: Expected proportion of anomalies (0 to 0.5)
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (model, results_df) where results_df includes:
        - 'anomaly' column: binary (0=Normal, 1=Anomaly) [-1 like sklearn]
        - 'anomaly_label' column: text ('Normal' or 'Anomaly')
        - 'anomaly_score' column: decision function values
    """
    # Use all numeric columns if feature_columns not specified
    if feature_columns is None:
        feature_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    # Extract numeric features only
    X = df[feature_columns].values
    model = train_isolation_forest(X, contamination=contamination, random_state=random_state)
    
    # Get predictions and scores
    predictions = detect_anomalies(model, X)
    scores = get_anomaly_scores(model, X)
    
    # Create result dataframe
    df_result = df.copy()
    df_result = label_anomalies(df_result, predictions)
    
    # Add binary anomaly column (1=Anomaly, -1=Normal for sklearn compatibility)
    df_result['anomaly'] = predictions  # -1 for anomaly, 1 for normal
    
    # Add anomaly scores
    df_result['anomaly_score'] = scores
    
    return model, df_result


def save_anomaly_model(model: IsolationForest, filepath: str) -> None:
    """
    Save the trained anomaly detection model to disk.

    Args:
        model: Fitted IsolationForest model
        filepath: Path to save the model
    """
    joblib.dump(model, filepath)
    print(f"Saved anomaly detection model to {filepath}")


def load_anomaly_model(filepath: str) -> IsolationForest:
    """
    Load a pre-trained anomaly detection model from disk.

    Args:
        filepath: Path to the saved model

    Returns:
        Loaded IsolationForest model
    """
    model = joblib.load(filepath)
    print(f"Loaded anomaly detection model from {filepath}")
    return model


def get_anomaly_summary(df: pd.DataFrame) -> dict:
    """
    Generate summary statistics about detected anomalies.

    Args:
        df: DataFrame with anomaly labels

    Returns:
        Dictionary with anomaly statistics
    """
    total = len(df)
    anomalies = (df['anomaly_label'] == 'Anomaly').sum()
    normal = (df['anomaly_label'] == 'Normal').sum()

    return {
        'total_samples': total,
        'anomalies': int(anomalies),
        'normal': int(normal),
        'anomaly_percentage': round(100 * anomalies / total, 2)
    }
