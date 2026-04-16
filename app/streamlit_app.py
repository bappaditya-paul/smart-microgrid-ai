"""
Streamlit Dashboard for Smart Microgrid Anomaly Detection
Interactive web application for visualizing grid stability and anomalies.
"""
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data, handle_missing_values, get_feature_columns

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data_loader import load_data, handle_missing_values, get_feature_columns
from src.preprocessing import normalize_features
from src.anomaly_detection import detect_anomalies_dataframe, get_anomaly_summary
from src.model import (create_stability_classifier, train_stability_model,
                       split_data, predict_stability, get_feature_importance)
from src.decision_system import create_decision_report
from src.visualization import (plot_voltage_vs_time, plot_stability_distribution,
                                plot_anomaly_distribution, plot_feature_importance,
                                plot_stability_vs_anomaly)


# Page configuration
st.set_page_config(
    page_title="Smart Microgrid Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_dataset(file_path: str) -> pd.DataFrame:
    """Load and cache the dataset."""
    return load_data(file_path)


@st.cache_data
def preprocess_data(df: pd.DataFrame) -> tuple:
    """Preprocess data and prepare for modeling."""
    df_clean = handle_missing_values(df)
    feature_cols, target_col, _ = get_feature_columns(df_clean)
    
    # Make sure Grid Stability exists
    if target_col not in df_clean.columns:
        st.error(f"Target column '{target_col}' not found in data")
        st.stop()
    
    X = df_clean[feature_cols].values
    
    # Convert target to numeric if needed
    if df_clean[target_col].dtype == 'object':
        stability_map = {'Low': 0, 'Medium': 1, 'High': 2}
        y = df_clean[target_col].map(stability_map).values
    else:
        y = df_clean[target_col].values
    
    X_normalized, scaler = normalize_features(X, method='standard')
    
    return df_clean, feature_cols, target_col, X_normalized, y, scaler


@st.cache_resource
def train_models_cached(X: np.ndarray, y: np.ndarray) -> tuple:
    """Train and cache the anomaly and stability models."""
    # Train models
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    
    stability_model = create_stability_classifier(n_estimators=100, max_depth=15)
    stability_model = train_stability_model(stability_model, X_train, y_train)
    
    return stability_model, X_test, y_test


def main():
    """Main function to run the Streamlit dashboard."""
    
    # Sidebar
    st.sidebar.title("⚡ Smart Microgrid AI")
    st.sidebar.markdown("Anomaly Detection & Stability Prediction System")
    st.sidebar.markdown("---")
    
    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["📊 Dashboard", "🔍 Anomalies", "📈 Stability", "⚠️ Alerts", "📁 Data"]
    )
    
    st.sidebar.markdown("---")
    
    # Load data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'smart_grid_stability_dataset.csv')
    
    try:
        df_raw = load_dataset(data_path)
        df_clean, feature_cols, target_col, X_normalized, y, scaler = preprocess_data(df_raw)
        
        # Run anomaly detection
        anomaly_model, df_anom = detect_anomalies_dataframe(df_clean, contamination=0.1)
        
        # Train stability model
        stability_model, X_test, y_test = train_models_cached(X_normalized, y)
        
        # Get stability predictions
        stability_pred = predict_stability(stability_model, X_normalized)
        stability_map_rev = {0: 'Low', 1: 'Medium', 2: 'High'}
        
        # Combine results
        df_results = df_anom.copy()
        df_results['stab'] = stability_pred
        df_results['stability_pred'] = df_results['stab'].map(stability_map_rev)
        
        # Add decisions
        df_results = create_decision_report(df_results)
        
    except Exception as e:
        st.error(f"Error loading or processing data: {str(e)}")
        st.stop()
    
    # Render pages
    if page == "📊 Dashboard":
        show_dashboard(df_results)
    elif page == "🔍 Anomalies":
        show_anomalies_page(df_results)
    elif page == "📈 Stability":
        show_stability_page(df_results, stability_model, feature_cols)
    elif page == "⚠️ Alerts":
        show_alerts_page(df_results)
    elif page == "📁 Data":
        show_data_explorer(df_results)


def show_dashboard(df: pd.DataFrame):
    """Show the dashboard page."""
    st.title("📊 Smart Microgrid Dashboard")
    st.markdown("Real-time monitoring and analysis of grid stability and anomalies")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total = len(df)
    anomalies = (df['anomaly_label'] == 'Anomaly').sum() if 'anomaly_label' in df.columns else 0
    low_stab = (df['stability_pred'] == 'Low').sum() if 'stability_pred' in df.columns else 0
    critical = (df['decision'] == 'ALERT: Fault detected').sum() if 'decision' in df.columns else 0
    
    col1.metric("Total Records", f"{total:,}")
    col2.metric("⚠️ Anomalies", f"{anomalies}", f"{100*anomalies/total:.1f}%" if total > 0 else "0%")
    col3.metric("🔴 Low Stability", f"{low_stab}", f"{100*low_stab/total:.1f}%" if total > 0 else "0%")
    col4.metric("🚨 Critical", f"{critical}", f"{100*critical/total:.1f}%" if total > 0 else "0%")
    
    st.markdown("---")
    
    # Plots
    col1, col2 = st.columns(2)
    
    try:
        with col1:
            st.subheader("Grid Stability Distribution")
            fig1 = plot_stability_distribution(df)
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)
        
        with col2:
            st.subheader("Anomaly Detection Results")
            fig2 = plot_anomaly_distribution(df)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)
    except Exception as e:
        st.warning(f"Could not display charts: {e}")
    
    st.markdown("---")
    
    # Voltage analysis
    try:
        st.subheader("🔌 Voltage vs Time (Sample)")
        fig3 = plot_voltage_vs_time(df, sample_size=1000)
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)
    except Exception as e:
        st.warning(f"Could not display voltage plot: {e}")


def show_anomalies_page(df: pd.DataFrame):
    """Show anomaly detection page."""
    st.title("🔍 Anomaly Detection Results")
    st.markdown("Isolation Forest anomaly detection results")
    
    # Stats
    if 'anomaly_label' in df.columns:
        summary = get_anomaly_summary(df)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", f"{summary['total_samples']:,}")
        col2.metric("Normal", f"{summary['normal']:,}")
        col3.metric("Anomalies", f"{summary['anomalies']:,}")
        
        st.markdown("---")
        
        # Anomaly records
        st.subheader("Anomalous Records")
        anomalies = df[df['anomaly_label'] == 'Anomaly']
        
        if len(anomalies) > 0:
            st.metric(f"Found {len(anomalies)} anomalies")
            
            # Show sample
            cols_to_show = ['Voltage (V)', 'Current (A)', 'Frequency (Hz)',
                           'stability_pred', 'anomaly_score']
            cols_to_show = [c for c in cols_to_show if c in anomalies.columns]
            
            st.dataframe(anomalies[cols_to_show].head(50), use_container_width=True)
            
            # Download
            csv = anomalies.to_csv(index=False)
            st.download_button(
                "📥 Download Anomaly Records",
                data=csv,
                file_name="anomalies.csv",
                mime="text/csv"
            )
        else:
            st.success("✅ No anomalies detected!")
    else:
        st.warning("Anomaly detection data not available")


def show_stability_page(df: pd.DataFrame, model, feature_cols: list):
    """Show stability prediction page."""
    st.title("📈 Stability Prediction")
    st.markdown("Random Forest predictions for grid stability")
    
    # Distribution
    st.subheader("Stability Distribution")
    
    if 'stability_pred' in df.columns:
        stab_counts = df['stability_pred'].value_counts()
        
        col1, col2, col3 = st.columns(3)
        for i, (stab, count) in enumerate(stab_counts.items()):
            pct = 100 * count / len(df)
            if i == 0:
                col1.metric(f"{stab} Stability", f"{count}", f"{pct:.1f}%")
            elif i == 1:
                col2.metric(f"{stab} Stability", f"{count}", f"{pct:.1f}%")
            else:
                col3.metric(f"{stab} Stability", f"{count}", f"{pct:.1f}%")
    
    st.markdown("---")
    
    # Feature importance
    st.subheader("🔑 Top Features")
    try:
        importance_dict = get_feature_importance(model, feature_cols)
        fig = plot_feature_importance(importance_dict, top_n=10)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as e:
        st.warning(f"Could not show feature importance: {e}")
    
    st.markdown("---")
    
    # Data preview
    st.subheader("📋 Sample Data")
    cols_to_show = ['Voltage (V)', 'Current (A)', 'Power Factor (PF)',
                   'Frequency (Hz)', 'stability_pred']
    cols_to_show = [c for c in cols_to_show if c in df.columns]
    st.dataframe(df[cols_to_show].head(100), use_container_width=True)


def show_alerts_page(df: pd.DataFrame):
    """Show alerts and decisions page."""
    st.title("⚠️ Alerts & Decisions")
    st.markdown("System decisions and recommended actions")
    
    # Decision summary
    if 'decision' in df.columns:
        decision_counts = df['decision'].value_counts()
        
        col1, col2, col3 = st.columns(3)
        decisions = ['ALERT: Fault detected', 'Reduce load / Redistribute energy', 'System stable']
        
        for i, decision in enumerate(decisions):
            count = decision_counts.get(decision, 0)
            pct = 100 * count / len(df)
            if i == 0:
                col1.metric("🚨 Fault Alerts", f"{count}", f"{pct:.1f}%")
            elif i == 1:
                col2.metric("⚠️ Reduce Load", f"{count}", f"{pct:.1f}%")
            else:
                col3.metric("✅ Stable", f"{count}", f"{pct:.1f}%")
        
        st.markdown("---")
        
        # Critical cases
        st.subheader("🚨 Critical Cases Requiring Action")
        critical =df[df['decision'] != 'System stable']
        
        if len(critical) > 0:
            st.write(f"**{len(critical)} cases require attention**")
            
            cols_to_show = ['Voltage (V)', 'Current (A)', 'Frequency (Hz)',
                           'stability_pred', 'anomaly_label', 'decision']
            cols_to_show = [c for c in cols_to_show if c in critical.columns]
            
            st.dataframe(critical[cols_to_show].head(50), use_container_width=True)
            
            # Download
            csv = critical.to_csv(index=False)
            st.download_button(
                "📥 Download Critical Cases",
                data=csv,
                file_name="critical_cases.csv",
                mime="text/csv"
            )
        else:
            st.success("✅ All systems normal - no critical cases detected!")
    else:
        st.warning("Decision data not available")


def show_data_explorer(df: pd.DataFrame):
    """Show data explorer page."""
    st.title("📁 Data Explorer")
    st.markdown("Browse and analyze the complete dataset")
    
    # Overview
    st.subheader("Dataset Overview")
    col1, col2 = st.columns(2)
    col1.metric("Total Rows", f"{len(df):,}")
    col2.metric("Total Columns", len(df.columns))
    
    st.markdown("---")
    
    # Raw data
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(100), use_container_width=True)
    
    st.markdown("---")
    
    # Download
    st.subheader("📥 Download Dataset")
    csv = df.to_csv(index=False)
    st.download_button(
        "📥 Download Full Results",
        data=csv,
        file_name="smart_grid_results.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    
    # Statistics
    st.subheader("📊 Statistics")
    numeric_df = df.select_dtypes(include=[np.number])
    st.write(numeric_df.describe())


if __name__ == "__main__":
    main()