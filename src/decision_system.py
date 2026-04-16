"""
Decision System Module
Implements rule-based logic for generating alerts and recommendations.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple


# Stability level mappings
STABILITY_MAP = {0: 'Low', 1: 'Medium', 2: 'High'}
STABILITY_MAP_REVERSE = {'Low': 0, 'Medium': 1, 'High': 2}


def generate_alert(is_anomaly: bool, stability_level: str,
                   anomaly_score: float = None) -> Dict:
    """
    Generate an alert based on anomaly detection and stability prediction.

    Args:
        is_anomaly: Whether an anomaly was detected
        stability_level: Predicted stability level ('Low', 'Medium', 'High')
        anomaly_score: Optional anomaly score

    Returns:
        Dictionary with alert information
    """
    alert = {
        'has_alert': False,
        'alert_type': None,
        'severity': None,
        'message': None
    }

    # Check for anomaly
    if is_anomaly:
        alert['has_alert'] = True
        alert['alert_type'] = 'anomaly'
        alert['severity'] = 'high'
        alert['message'] = '⚠️ ANOMALY DETECTED: Unusual grid behavior detected!'

    # Check for unstable grid
    if stability_level == 'Low':
        alert['has_alert'] = True
        alert['alert_type'] = 'instability'
        alert['severity'] = 'critical'
        alert['message'] = '🚨 GRID INSTABILITY: Low stability detected!'

    # Combine alerts if both conditions
    if is_anomaly and stability_level == 'Low':
        alert['alert_type'] = 'critical'
        alert['severity'] = 'critical'
        alert['message'] = '🚨 CRITICAL: Anomaly AND grid instability detected!'

    if anomaly_score is not None and anomaly_score < -0.5:
        alert['anomaly_score'] = anomaly_score

    return alert


def generate_recommendations(stability_level: str, is_anomaly: bool,
                             row: pd.Series = None) -> List[str]:
    """
    Generate recommendations based on grid state.

    Args:
        stability_level: Current stability level
        is_anomaly: Whether anomaly is detected
        row: Optional DataFrame row with additional metrics

    Returns:
        List of recommendation strings
    """
    recommendations = []

    # Recommendations based on stability
    if stability_level == 'Low':
        recommendations.extend([
            "🔴 REDUCE LOAD: Immediately reduce energy consumption in non-critical areas",
            "🔴 REDISTRIBUTE ENERGY: Balance load across transformers",
            "🔴 CHECK BATTERY: Verify battery storage levels and charging status",
            "🔴 INSPECT TRANSFORMERS: Check for transformer overload conditions"
        ])
    elif stability_level == 'Medium':
        recommendations.extend([
            "🟡 MONITOR CLOSELY: Continue monitoring grid parameters",
            "🟡 PREPARE BACKUP: Ready backup power systems",
            "🟡 REVIEW LOAD: Consider reducing non-essential loads"
        ])
    else:  # High stability
        recommendations.append("🟢 GRID STABLE: Continue normal operations")

    # Additional recommendations for anomalies
    if is_anomaly:
        recommendations.extend([
            "🔍 INVESTIGATE: Inspect equipment for potential faults",
            "🔍 CHECK SENSORS: Verify sensor readings are accurate",
            "🔍 REVIEW LOGS: Check recent events for root cause"
        ])

    # Specific recommendations based on metrics
    if row is not None:
        # Check battery level
        if 'Battery Storage Level (%)' in row and row['Battery Storage Level (%)'] < 30:
            recommendations.append("🔋 LOW BATTERY: Charge battery storage systems")

        # Check transformer load
        if 'Transformer Load (%)' in row and row['Transformer Load (%)'] > 90:
            recommendations.append("⚡ OVERLOAD: Reduce transformer load immediately")

        # Check harmonic distortion
        if 'Harmonic Distortion (%)' in row and row['Harmonic Distortion (%)'] > 4:
            recommendations.append("📉 HARMONICS: Install/check harmonic filters")

        # Check frequency
        if 'Frequency (Hz)' in row:
            freq = row['Frequency (Hz)']
            if freq < 49.5 or freq > 50.5:
                recommendations.append("📊 FREQUENCY: Adjust frequency to nominal 50 Hz")

    return recommendations


def create_decision_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a comprehensive decision report for all rows.

    Args:
        df: DataFrame with anomaly and stability predictions

    Returns:
        DataFrame with added alert, recommendation, and decision columns
    """
    df_result = df.copy()

    alerts = []
    all_recommendations = []
    decisions = []

    for idx, row in df_result.iterrows():
        is_anomaly = row.get('anomaly', 1) == -1  # -1 is anomaly in sklearn
        stability = row.get('Grid Stability', 'Medium')
        
        # Map stability to numeric: extract first value or use default
        stability_val = row.get('stab', 1)  # Default to 1 (Medium)
        if isinstance(stability_val, str):
            stability_val = {'Low': 0, 'Medium': 1, 'High': 2}.get(stability_val, 1)

        # Generate decision
        if is_anomaly:
            decision = "ALERT: Fault detected"
        elif stability_val == 0 or stability == 'Low':
            decision = "Reduce load / Redistribute energy"
        else:
            decision = "System stable"
        
        decisions.append(decision)

        alert = generate_alert(
            is_anomaly=is_anomaly,
            stability_level=stability,
            anomaly_score=row.get('anomaly_score')
        )
        alerts.append(alert)

        recs = generate_recommendations(
            stability_level=stability,
            is_anomaly=is_anomaly,
            row=row
        )
        all_recommendations.append('; '.join(recs))

    df_result['alert_info'] = alerts
    df_result['recommendations'] = all_recommendations
    df_result['decision'] = decisions

    return df_result


def get_critical_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter and return only critical rows (anomalies or low stability).

    Args:
        df: DataFrame with predictions

    Returns:
        Filtered DataFrame with critical rows only
    """
    critical_mask = (
        (df['anomaly_label'] == 'Anomaly') |
        (df['Grid Stability'] == 'Low')
    )
    return df[critical_mask].copy()


def count_alerts(df: pd.DataFrame) -> Dict:
    """
    Count different types of alerts in the dataset.

    Args:
        df: DataFrame with anomaly and stability data

    Returns:
        Dictionary with alert counts
    """
    anomalies = (df['anomaly_label'] == 'Anomaly').sum()
    low_stability = (df['Grid Stability'] == 'Low').sum()
    critical = ((df['anomaly_label'] == 'Anomaly') &
                (df['Grid Stability'] == 'Low')).sum()

    return {
        'anomaly_count': int(anomalies),
        'low_stability_count': int(low_stability),
        'critical_count': int(critical),
        'total_alerts': int(anomalies + low_stability - critical)
    }
