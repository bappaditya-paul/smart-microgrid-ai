"""
Visualization Module
Creates plots and graphs for smart grid data analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Optional, Tuple


# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_voltage_vs_time(df: pd.DataFrame, sample_size: int = 100,
                         highlight_anomalies: bool = True,
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot Voltage vs Time (sample) with optional anomaly highlighting.

    Args:
        df: DataFrame with voltage and anomaly data
        sample_size: Number of samples to plot
        highlight_anomalies: Whether to highlight anomalous points
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Sample data if too large
    if len(df) > sample_size:
        plot_df = df.head(sample_size).copy()
    else:
        plot_df = df.copy()

    x_axis = np.arange(len(plot_df))

    # Plot normal points
    normal_mask = plot_df.get('anomaly_label', 'Normal') == 'Normal'
    ax.scatter(x_axis[normal_mask], plot_df.loc[normal_mask, 'Voltage (V)'].values,
               alpha=0.6, label='Normal', color='green', s=30)

    # Plot anomaly points if highlighting
    if highlight_anomalies:
        anomaly_mask = ~normal_mask
        if anomaly_mask.any():
            ax.scatter(x_axis[anomaly_mask], plot_df.loc[anomaly_mask, 'Voltage (V)'].values,
                       alpha=0.8, label='Anomaly', color='red', s=50, marker='x')

    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Voltage (V)', fontsize=12)
    ax.set_title('Voltage vs Time with Anomaly Detection', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved voltage plot to {save_path}")

    return fig


def plot_stability_distribution(df: pd.DataFrame,
                                save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot the distribution of grid stability classes.

    Args:
        df: DataFrame with stability data
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Count plot
    stability_counts = df['Grid Stability'].value_counts()
    colors = ['red', 'orange', 'green']  # Low=red, Medium=orange, High=green
    ordered_counts = stability_counts.reindex(['Low', 'Medium', 'High'])

    axes[0].bar(ordered_counts.index, ordered_counts.values, color=colors)
    axes[0].set_xlabel('Stability Level', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title('Grid Stability Distribution', fontsize=14)

    # Add value labels
    for i, v in enumerate(ordered_counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', fontsize=11)

    # Pie chart
    axes[1].pie(ordered_counts.values, labels=ordered_counts.index,
                colors=colors, autopct='%1.1f%%', startangle=90,
                explode=(0.05, 0, 0))  # Slightly explode 'Low' slice
    axes[1].set_title('Stability Proportion', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved stability distribution plot to {save_path}")

    return fig


def plot_anomaly_distribution(df: pd.DataFrame,
                              save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot the distribution of anomalies.

    Args:
        df: DataFrame with anomaly labels
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    anomaly_counts = df['anomaly_label'].value_counts()

    # Bar plot
    colors = ['red' if x == 'Anomaly' else 'green' for x in anomaly_counts.index]
    axes[0].bar(anomaly_counts.index, anomaly_counts.values, color=colors)
    axes[0].set_xlabel('Classification', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title('Anomaly Detection Results', fontsize=14)

    # Add value labels
    for i, (idx, v) in enumerate(zip(anomaly_counts.index, anomaly_counts.values)):
        axes[0].text(i, v + 10, str(v), ha='center', fontsize=11)

    # Pie chart
    axes[1].pie(anomaly_counts.values, labels=anomaly_counts.index,
                colors=colors, autopct='%1.1f%%', startangle=90,
                explode=(0.05, 0))
    axes[1].set_title('Anomaly Proportion', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved anomaly distribution plot to {save_path}")

    return fig


def plot_feature_importance(importance_dict: dict, top_n: int = 10,
                            save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot feature importance from the model.

    Args:
        importance_dict: Dictionary of feature importances
        top_n: Number of top features to display
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Get top N features
    top_features = dict(list(importance_dict.items())[:top_n])

    features = list(top_features.keys())
    importances = list(top_features.values())

    # Create horizontal bar plot
    y_pos = np.arange(len(features))
    ax.barh(y_pos, importances, color='steelblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=10)
    ax.invert_yaxis()  # Highest importance at top
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances', fontsize=14)

    # Add value labels
    for i, v in enumerate(importances):
        ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved feature importance plot to {save_path}")

    return fig


def plot_correlation_heatmap(df: pd.DataFrame,
                             save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot correlation heatmap of numeric features.

    Args:
        df: DataFrame with numeric features
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(14, 12))

    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    # Calculate correlation matrix
    corr_matrix = numeric_df.corr()

    # Create heatmap
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})

    ax.set_title('Feature Correlation Heatmap', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved correlation heatmap to {save_path}")

    return fig


def plot_stability_vs_anomaly(df: pd.DataFrame,
                              save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot relationship between stability and anomalies.

    Args:
        df: DataFrame with stability and anomaly data
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Create contingency table
    contingency = pd.crosstab(df['Grid Stability'], df['anomaly_label'])

    # Plot stacked bar chart
    contingency.plot(kind='bar', stacked=True, ax=ax,
                     color=['green', 'red'], alpha=0.8)

    ax.set_xlabel('Grid Stability', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Anomalies by Stability Level', fontsize=14)
    ax.legend(['Normal', 'Anomaly'], title='Classification')
    ax.tick_params(axis='x', rotation=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved stability vs anomaly plot to {save_path}")

    return fig


def plot_scatter_with_anomalies(df: pd.DataFrame, x_col: str, y_col: str,
                                save_path: Optional[str] = None) -> plt.Figure:
    """
    Create scatter plot of two features with anomalies highlighted.

    Args:
        df: DataFrame with data
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        save_path: Optional path to save the figure

    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Separate normal and anomaly points
    normal_df = df[df['anomaly_label'] == 'Normal']
    anomaly_df = df[df['anomaly_label'] == 'Anomaly']

    # Plot normal points
    ax.scatter(normal_df[x_col], normal_df[y_col],
               alpha=0.5, label='Normal', color='green', s=30)

    # Plot anomaly points
    ax.scatter(anomaly_df[x_col], anomaly_df[y_col],
               alpha=0.8, label='Anomaly', color='red', s=50,
               edgecolors='darkred', linewidth=1)

    ax.set_xlabel(x_col, fontsize=12)
    ax.set_ylabel(y_col, fontsize=12)
    ax.set_title(f'{y_col} vs {x_col} with Anomalies', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved scatter plot to {save_path}")

    return fig


def close_all_figures():
    """Close all open matplotlib figures to free memory."""
    plt.close('all')
