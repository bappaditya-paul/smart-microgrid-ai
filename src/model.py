"""
Model Module
Implements Random Forest classifier for grid stability prediction.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


def create_stability_classifier(n_estimators: int = 100, random_state: int = 42,
                                max_depth: int = 10) -> RandomForestClassifier:
    """
    Create a Random Forest classifier for stability prediction.

    Args:
        n_estimators: Number of trees in the forest
        random_state: Random seed for reproducibility
        max_depth: Maximum depth of trees

    Returns:
        Unfitted RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        class_weight='balanced'  # Handle imbalanced classes
    )
    return model


def train_stability_model(model: RandomForestClassifier, X_train: np.ndarray,
                          y_train: np.ndarray) -> RandomForestClassifier:
    """
    Train the stability prediction model.

    Args:
        model: RandomForestClassifier (unfitted)
        X_train: Training features
        y_train: Training labels

    Returns:
        Fitted RandomForestClassifier
    """
    model.fit(X_train, y_train)
    print(f"Trained stability model with {len(X_train)} samples")
    return model


def evaluate_model(model: RandomForestClassifier, X_test: np.ndarray,
                   y_test: np.ndarray, class_names: list = None) -> dict:
    """
    Evaluate the trained model and return metrics.

    Args:
        model: Fitted RandomForestClassifier
        X_test: Test features
        y_test: Test labels
        class_names: Optional list of class names for report

    Returns:
        Dictionary with evaluation metrics
    """
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'predictions': y_pred,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

    print(f"Model Accuracy: {metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=class_names,
                                zero_division=0))

    return metrics


def predict_stability(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """
    Predict stability class for input data.

    Args:
        model: Fitted RandomForestClassifier
        X: Feature array

    Returns:
        Array of predicted stability classes (0=Low, 1=Medium, 2=High)
    """
    return model.predict(X)


def predict_stability_proba(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """
    Get probability scores for each stability class.

    Args:
        model: Fitted RandomForestClassifier
        X: Feature array

    Returns:
        Array of shape (n_samples, n_classes) with probabilities
    """
    return model.predict_proba(X)


def get_feature_importance(model: RandomForestClassifier,
                           feature_names: list) -> dict:
    """
    Get feature importance scores from the trained model.

    Args:
        model: Fitted RandomForestClassifier
        feature_names: List of feature names

    Returns:
        Dictionary mapping feature names to importance scores
    """
    importances = model.feature_importances_
    importance_dict = dict(zip(feature_names, importances))
    # Sort by importance
    importance_dict = dict(sorted(importance_dict.items(),
                                  key=lambda x: x[1], reverse=True))
    return importance_dict


def save_stability_model(model: RandomForestClassifier, filepath: str) -> None:
    """
    Save the trained stability model to disk.

    Args:
        model: Fitted RandomForestClassifier
        filepath: Path to save the model
    """
    joblib.dump(model, filepath)
    print(f"Saved stability model to {filepath}")


def load_stability_model(filepath: str) -> RandomForestClassifier:
    """
    Load a pre-trained stability model from disk.

    Args:
        filepath: Path to the saved model

    Returns:
        Loaded RandomForestClassifier
    """
    model = joblib.load(filepath)
    print(f"Loaded stability model from {filepath}")
    return model


def split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
               random_state: int = 42) -> tuple:
    """
    Split data into training and test sets.

    Args:
        X: Feature array
        y: Target array
        test_size: Proportion of data for testing
        random_state: Random seed

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state,
                            stratify=y)
