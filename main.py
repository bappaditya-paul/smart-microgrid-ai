"""
Main Entry Point for Smart Microgrid Anomaly Detection System

This script runs the complete pipeline:
1. Load and preprocess data
2. Train anomaly detection model (Isolation Forest)
3. Train stability prediction model (Random Forest)
4. Generate decisions
5. Generate plots
"""

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import load_data, handle_missing_values, get_feature_columns
from src.preprocessing import normalize_features
from src.anomaly_detection import detect_anomalies_dataframe, save_anomaly_model
from src.model import (
    create_stability_classifier, train_stability_model, 
    split_data, evaluate_model, predict_stability, 
    get_feature_importance, save_stability_model
)
from src.decision_system import create_decision_report
from src.visualization import (
    plot_voltage_vs_time, plot_stability_distribution,
    plot_anomaly_distribution, plot_feature_importance,
    plot_correlation_heatmap, plot_stability_vs_anomaly,
    close_all_figures
)
import joblib


# Configuration
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'smart_grid_stability_dataset.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')

# Ensure output directories exist
for dir_path in [OUTPUT_DIR, PLOTS_DIR, MODEL_DIR]:
    os.makedirs(dir_path, exist_ok=True)


def main():
    """Run the complete smart microgrid analysis pipeline."""
    print("=" * 70)
    print("AI-Based Smart Microgrid Anomaly Detection System")
    print("=" * 70)
    print()

    try:
        # ==========================================
        # STEP 1: Load and Preprocess Data
        # ==========================================
        print("STEP 1: Loading and preprocessing data...")
        print("-" * 70)

        df = load_data(DATA_PATH)
        print(f"Dataset shape: {df.shape}")

        df = handle_missing_values(df)
        feature_cols, target_col, _ = get_feature_columns(df)
        print(f"Feature columns: {len(feature_cols)}")
        print(f"Target column: {target_col}\n")

        # ==========================================
        # STEP 2: Anomaly Detection
        # ==========================================
        print("STEP 2: Running Anomaly Detection (Isolation Forest)...")
        print("-" * 70)

        anomaly_model, df = detect_anomalies_dataframe(df=df, contamination=0.1)

        anomaly_count = (df['anomaly'] == -1).sum()
        normal_count = (df['anomaly'] == 1).sum()
        print(f"Anomalies detected: {anomaly_count}")
        print(f"Normal samples: {normal_count}")
        print(f"Anomaly percentage: {100*anomaly_count/len(df):.2f}%\n")

        save_anomaly_model(anomaly_model, os.path.join(MODEL_DIR, 'anomaly_model.pkl'))

        # ==========================================
        # STEP 3: Stability Prediction
        # ==========================================
        print("STEP 3: Training Stability Prediction Model...")
        print("-" * 70)

        X = df[feature_cols].values
        
        # Convert target to numeric if needed
        if df[target_col].dtype == 'object':
            stability_map = {'Low': 0, 'Medium': 1, 'High': 2}
            y = df[target_col].map(stability_map).values
        else:
            y = df[target_col].values

        # Split and normalize
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        X_train_norm, scaler = normalize_features(X_train, method='standard')
        X_test_norm = scaler.transform(X_test)
        X_norm = scaler.transform(X)

        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")

        # Train model
        model = create_stability_classifier(n_estimators=100, max_depth=15)
        model = train_stability_model(model, X_train_norm, y_train)

        # Evaluate
        metrics = evaluate_model(model, X_test_norm, y_test, 
                                class_names=['Low', 'Medium', 'High'])
        print(f"Model Accuracy: {metrics['accuracy']:.4f}\n")

        # Feature importance
        importance_dict = get_feature_importance(model, feature_cols)
        print("Top 5 Important Features:")
        for i, (feat, imp) in enumerate(list(importance_dict.items())[:5], 1):
            print(f"  {i}. {feat}: {imp:.4f}\n")

        # Predict for all data
        predictions = predict_stability(model, X_norm)
        stability_map_rev = {0: 'Low', 1: 'Medium', 2: 'High'}
        df['stab'] = predictions
        df['stability_pred'] = df['stab'].map(stability_map_rev)

        # Save model and scaler
        save_stability_model(model, os.path.join(MODEL_DIR, 'stability_model.pkl'))
        joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))

        # ==========================================
        # STEP 4: Decision System
        # ==========================================
        print("STEP 4: Generating Decisions...")
        print("-" * 70)

        df = create_decision_report(df)

        alert_cnt = (df['decision'] == 'ALERT: Fault detected').sum()
        reduce_cnt = (df['decision'] == 'Reduce load / Redistribute energy').sum()
        stable_cnt = (df['decision'] == 'System stable').sum()

        print(f"Alert decisions: {alert_cnt}")
        print(f"Reduce load decisions: {reduce_cnt}")
        print(f"Stable decisions: {stable_cnt}\n")

        # ==========================================
        # STEP 5: Generate Plots
        # ==========================================
        print("STEP 5: Generating Visualizations...")
        print("-" * 70)

        plots_config = [
            ('voltage_vs_time.png', lambda: plot_voltage_vs_time(
                df, sample_size=1000, save_path=os.path.join(PLOTS_DIR, 'voltage_vs_time.png')
            )),
            ('stability_distribution.png', lambda: plot_stability_distribution(
                df, save_path=os.path.join(PLOTS_DIR, 'stability_distribution.png')
            )),
            ('anomaly_distribution.png', lambda: plot_anomaly_distribution(
                df, save_path=os.path.join(PLOTS_DIR, 'anomaly_distribution.png')
            )),
            ('feature_importance.png', lambda: plot_feature_importance(
                importance_dict, top_n=10, save_path=os.path.join(PLOTS_DIR, 'feature_importance.png')
            )),
            ('correlation_heatmap.png', lambda: plot_correlation_heatmap(
                df, save_path=os.path.join(PLOTS_DIR, 'correlation_heatmap.png')
            )),
            ('stability_vs_anomaly.png', lambda: plot_stability_vs_anomaly(
                df, save_path=os.path.join(PLOTS_DIR, 'stability_vs_anomaly.png')
            ))
        ]

        for name, plot_func in plots_config:
            try:
                plot_func()
                close_all_figures()
                print(f"✓ {name}")
            except Exception as e:
                print(f"⚠ {name}: {str(e)[:50]}")

        print()

        # ==========================================
        # STEP 6: Save Results
        # ==========================================
        print("STEP 6: Saving Results...")
        print("-" * 70)

        results_file = os.path.join(OUTPUT_DIR, 'results.csv')
        df.to_csv(results_file, index=False)
        print(f"✓ Results saved to {results_file}")

        critical_df = df[df['decision'] != 'System stable']
        critical_file = os.path.join(OUTPUT_DIR, 'critical_cases.csv')
        critical_df.to_csv(critical_file, index=False)
        print(f"✓ Critical cases saved to {critical_file}\n")

        # ==========================================
        # Summary
        # ==========================================
        print("=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Total samples: {len(df)}")
        print(f"Anomalies: {anomaly_count} ({100*anomaly_count/len(df):.2f}%)")
        print(f"Model accuracy: {metrics['accuracy']:.4f}")
        print(f"Critical cases: {len(critical_df)} ({100*len(critical_df)/len(df):.2f}%)")
        print(f"\nOutput directory: {OUTPUT_DIR}")
        print("✓ Pipeline completed successfully!")
        print("=" * 70)

        return True

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
