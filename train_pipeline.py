"""
Complete Training Pipeline for AQI Prediction System
Run this script to train all models and generate comprehensive results
"""

import sys
import os
import json
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import AQIDataPreprocessor
from model_train import AQIModelTrainer
from utils import AQIVisualizer, MetricsCalculator, DataExporter, SHAPAnalyzer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def setup_directories():
    """Create necessary directories for outputs"""
    directories = ['models', 'outputs', 'plots']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"[OK] Created/verified directory: {directory}/")


def load_and_preprocess_data(data_dir='data', level='city_hour'):
    """
    Load and preprocess all datasets
    
    Args:
        data_dir (str): Directory containing CSV files
        level (str): Processing level
        
    Returns:
        tuple: preprocessor, processed dataframe
    """
    print("\n" + "="*80)
    print("STEP 1: DATA LOADING AND PREPROCESSING")
    print("="*80 + "\n")
    
    # Initialize preprocessor
    preprocessor = AQIDataPreprocessor(random_state=42)
    
    # Load datasets
    try:
        datasets = preprocessor.load_datasets(
            stations_path=f'{data_dir}/stations.csv',
            stations_hour_path=f'{data_dir}/station_hour.csv',
            station_day_path=f'{data_dir}/station_day.csv',
            city_hour_path=f'{data_dir}/city_hour.csv',
            city_day_path=f'{data_dir}/city_day.csv'
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] Could not find data files in '{data_dir}/' directory")
        print("Please ensure all CSV files are present:")
        print("  - stations.csv")
        print("  - stations_hour.csv")
        print("  - station_day.csv")
        print("  - city_hour.csv")
        print("  - city_day.csv")
        sys.exit(1)
    
    # Preprocess data
    df_processed = preprocessor.preprocess_pipeline(
        datasets, 
        level=level,
        create_time_features=True,
        create_lags=True,
        create_rolling=True
    )
    
    # Save preprocessed data
    df_processed.to_csv('outputs/preprocessed_data.csv', index=False)
    print(f"[OK] Preprocessed data saved to outputs/preprocessed_data.csv")
    
    return preprocessor, df_processed, datasets


def prepare_train_test_data(preprocessor, df_processed):
    """
    Prepare train-test split
    
    Args:
        preprocessor: AQIDataPreprocessor instance
        df_processed: Preprocessed dataframe
        
    Returns:
        tuple: X_train, X_test, y_train, y_test (scaled and unscaled)
    """
    print("\n" + "="*80)
    print("STEP 2: TRAIN-TEST SPLIT")
    print("="*80 + "\n")
    
    # Prepare split
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(
        df_processed, 
        target_col='AQI',
        test_size=0.2,
        temporal_split=True
    )
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    print(f"\n[OK] Data split complete")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Features: {X_train.shape[1]}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test


def train_all_models(X_train, y_train, X_test, y_test):
    """
    Train all model types
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        AQIModelTrainer: Trained model trainer instance
    """
    print("\n" + "="*80)
    print("STEP 3: MODEL TRAINING")
    print("="*80 + "\n")
    
    trainer = AQIModelTrainer(random_state=42)
    
    # Train baseline models
    print("Training baseline models...")
    trainer.train_baseline_models(X_train, y_train, X_test, y_test)
    
    # Train advanced models
    print("\nTraining advanced models...")
    trainer.train_advanced_models(X_train, y_train, X_test, y_test)
    
    # Train LSTM (if TensorFlow available)
    try:
        print("\nTraining LSTM model...")
        trainer.train_lstm_model(X_train, y_train, X_test, y_test, 
                                sequence_length=24, epochs=50)
    except Exception as e:
        print(f"[WARN] LSTM training skipped: {str(e)}")
    
    # Create ensemble
    print("\nCreating ensemble model...")
    trainer.create_ensemble_model(X_test, y_test)
    
    return trainer


def hyperparameter_tuning(trainer, X_train, y_train):
    """
    Perform hyperparameter tuning for selected models
    
    Args:
        trainer: AQIModelTrainer instance
        X_train: Training features
        y_train: Training target
    """
    print("\n" + "="*80)
    print("STEP 4: HYPERPARAMETER TUNING (Optional)")
    print("="*80 + "\n")
    
    tuning_models = ['XGBoost', 'LightGBM', 'Random_Forest']
    
    for model_type in tuning_models:
        print(f"\nTuning {model_type}...")
        try:
            best_model = trainer.hyperparameter_tuning(
                X_train, y_train,
                model_type=model_type,
                n_iter=10,  # Reduced for faster execution
                cv=3
            )
            trainer.models[f'{model_type}_Tuned'] = best_model
            print(f"✓ {model_type} tuning complete")
        except Exception as e:
            print(f"⚠️  Tuning failed for {model_type}: {str(e)}")


def generate_visualizations(trainer, X_test, y_test, X_train):
    """
    Generate and save all visualizations
    
    Args:
        trainer: AQIModelTrainer instance
        X_test: Test features
        y_test: Test target
        X_train: Training features (for SHAP)
    """
    print("\n" + "="*80)
    print("STEP 5: GENERATING VISUALIZATIONS")
    print("="*80 + "\n")
    
    visualizer = AQIVisualizer()
    
    # 1. Model comparison plot
    print("Creating model comparison plots...")
    comparison_data = []
    for name, results in trainer.results.items():
        comparison_data.append({
            'Model': name,
            'RMSE': results['test_rmse'],
            'MAE': results['test_mae'],
            'R²': results['test_r2']
        })
    
    comparison_df = pd.DataFrame(comparison_data).sort_values('RMSE')
    comparison_df.to_csv('outputs/model_comparison.csv', index=False)
    
    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].barh(comparison_df['Model'], comparison_df['RMSE'], color='indianred')
    axes[0].set_xlabel('RMSE')
    axes[0].set_title('RMSE Comparison')
    axes[0].invert_yaxis()
    
    axes[1].barh(comparison_df['Model'], comparison_df['MAE'], color='lightsalmon')
    axes[1].set_xlabel('MAE')
    axes[1].set_title('MAE Comparison')
    axes[1].invert_yaxis()
    
    axes[2].barh(comparison_df['Model'], comparison_df['R²'], color='lightseagreen')
    axes[2].set_xlabel('R² Score')
    axes[2].set_title('R² Comparison')
    axes[2].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('plots/model_comparison.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: plots/model_comparison.png")
    
    # 2. Predictions vs Actual for best model
    print("\nCreating prediction plots...")
    best_model_name = trainer.best_model_name
    best_predictions = trainer.results[best_model_name]['predictions']
    
    fig = visualizer.plot_predictions_vs_actual(
        y_test.values, 
        best_predictions,
        title=f'{best_model_name} - Predictions vs Actual'
    )
    plt.savefig('plots/predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: plots/predictions_vs_actual.png")
    plt.close()
    
    # 3. Residual plots
    print("Creating residual plots...")
    fig = visualizer.plot_residuals(
        y_test.values,
        best_predictions,
        title=f'{best_model_name} - Residual Analysis'
    )
    plt.savefig('plots/residual_analysis.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: plots/residual_analysis.png")
    plt.close()
    
    # 4. Feature importance
    print("Creating feature importance plots...")
    for model_name in ['Random_Forest', 'XGBoost', 'LightGBM']:
        if model_name in trainer.models:
            model = trainer.models[model_name]
            if hasattr(model, 'feature_importances_'):
                fig = visualizer.plot_feature_importance(
                    X_test.columns,
                    model.feature_importances_,
                    top_n=20,
                    title=f'{model_name} - Feature Importance'
                )
                plt.savefig(f'plots/feature_importance_{model_name}.png', 
                           dpi=300, bbox_inches='tight')
                print(f"[OK] Saved: plots/feature_importance_{model_name}.png")
                plt.close()
    
    # 5. SHAP analysis (optional)
    try:
        print("\nPerforming SHAP analysis...")
        best_model = trainer.models[best_model_name]
        shap_analyzer = SHAPAnalyzer(best_model, X_train)
        shap_values = shap_analyzer.calculate_shap_values(X_test.sample(min(100, len(X_test))))
        
        if shap_values is not None:
            plt.figure()
            shap_analyzer.plot_feature_importance(X_test.sample(min(100, len(X_test))))
            plt.savefig('plots/shap_importance.png', dpi=300, bbox_inches='tight')
            print("[OK] Saved: plots/shap_importance.png")
            plt.close()
    except Exception as e:
        print(f"[WARN] SHAP analysis skipped: {str(e)}")


def generate_summary_report(trainer, preprocessor, df_processed):
    """
    Generate comprehensive summary report
    
    Args:
        trainer: AQIModelTrainer instance
        preprocessor: AQIDataPreprocessor instance
        df_processed: Processed dataframe
    """
    print("\n" + "="*80)
    print("STEP 6: GENERATING SUMMARY REPORT")
    print("="*80 + "\n")
    
    report = []
    report.append("="*80)
    report.append("AQI PREDICTION SYSTEM - TRAINING SUMMARY REPORT")
    report.append("="*80)
    report.append("")
    
    # Dataset information
    report.append("1. DATASET INFORMATION")
    report.append("-" * 80)
    report.append(f"Total samples: {len(df_processed):,}")
    report.append(f"Features: {df_processed.shape[1]}")
    report.append(f"Date range: {df_processed['Date'].min() if 'Date' in df_processed.columns else 'N/A'} to {df_processed['Date'].max() if 'Date' in df_processed.columns else 'N/A'}")
    report.append("")
    
    # Model performance
    report.append("2. MODEL PERFORMANCE SUMMARY")
    report.append("-" * 80)
    
    sorted_results = sorted(trainer.results.items(), key=lambda x: x[1]['test_rmse'])
    
    report.append(f"{'Rank':<6} {'Model':<25} {'RMSE':<12} {'MAE':<12} {'R²':<12}")
    report.append("-" * 80)
    
    for i, (name, results) in enumerate(sorted_results, 1):
        report.append(f"{i:<6} {name:<25} {results['test_rmse']:<12.3f} "
                     f"{results['test_mae']:<12.3f} {results['test_r2']:<12.3f}")
    
    report.append("")
    
    # Best model details
    report.append("3. BEST MODEL DETAILS")
    report.append("-" * 80)
    best_name, _, best_results = trainer.select_best_model()
    report.append(f"Model: {best_name}")
    report.append(f"RMSE: {best_results['test_rmse']:.3f}")
    report.append(f"MAE: {best_results['test_mae']:.3f}")
    report.append(f"R² Score: {best_results['test_r2']:.3f}")
    report.append("")
    
    # Key insights
    report.append("4. KEY INSIGHTS")
    report.append("-" * 80)
    
    # Performance improvement
    baseline_rmse = trainer.results['Linear_Regression']['test_rmse']
    best_rmse = best_results['test_rmse']
    improvement = (baseline_rmse - best_rmse) / baseline_rmse * 100
    
    report.append(f"• Performance improvement over baseline: {improvement:.1f}%")
    report.append(f"• Best performing model family: {'Ensemble' if 'Ensemble' in best_name else 'Tree-based'}")
    
    # Check if advanced models outperform baselines
    advanced_better = all(
        trainer.results.get(model, {'test_rmse': float('inf')})['test_rmse'] < baseline_rmse
        for model in ['LightGBM', 'CatBoost', 'XGBoost']
        if model in trainer.results
    )
    report.append(f"• Advanced models outperform baselines: {'Yes' if advanced_better else 'No'}")
    
    report.append("")
    
    # Recommendations
    report.append("5. RECOMMENDATIONS")
    report.append("-" * 80)
    report.append("• Use the ensemble model for production deployment")
    report.append("• Monitor model performance regularly and retrain with new data")
    report.append("• Consider incorporating weather data for improved accuracy")
    report.append("• Implement automated anomaly detection in production")
    report.append("")
    
    # Feature engineering insights
    report.append("6. FEATURE ENGINEERING")
    report.append("-" * 80)
    lag_features = [col for col in df_processed.columns if 'lag' in col.lower()]
    rolling_features = [col for col in df_processed.columns if 'rolling' in col.lower()]
    time_features = [col for col in df_processed.columns if col in ['hour', 'day', 'month', 'season', 'is_weekend']]
    
    report.append(f"• Lag features created: {len(lag_features)}")
    report.append(f"• Rolling window features: {len(rolling_features)}")
    report.append(f"• Time-based features: {len(time_features)}")
    report.append("")
    
    report.append("="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    # Save report
    report_text = "\n".join(report)
    with open('outputs/training_summary_report.txt', 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\n[OK] Report saved to outputs/training_summary_report.txt")


def save_predictions(trainer, X_test, y_test, df_processed):
    """
    Save predictions from best model
    
    Args:
        trainer: AQIModelTrainer instance
        X_test: Test features
        y_test: Test target
        df_processed: Processed dataframe
    """
    print("\n" + "="*80)
    print("STEP 7: SAVING PREDICTIONS")
    print("="*80 + "\n")
    
    best_model_name = trainer.best_model_name
    predictions = trainer.results[best_model_name]['predictions']
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'Actual_AQI': y_test.values,
        'Predicted_AQI': predictions,
        'Error': y_test.values - predictions,
        'Absolute_Error': np.abs(y_test.values - predictions)
    })
    
    # Add date if available
    if 'Datetime' in df_processed.columns:
        test_dates = df_processed['Datetime'].iloc[-len(y_test):].reset_index(drop=True)
        predictions_df['Datetime'] = test_dates
    elif 'Date' in df_processed.columns:
        test_dates = df_processed['Date'].iloc[-len(y_test):].reset_index(drop=True)
        predictions_df['Date'] = test_dates
    
    predictions_df.to_csv('outputs/predictions.csv', index=False)
    print("[OK] Predictions saved to outputs/predictions.csv")


def main():
    """
    Main training pipeline
    """
    print("\n" + "="*80)
    print("AQI PREDICTION SYSTEM - COMPLETE TRAINING PIPELINE")
    print("="*80 + "\n")
    
    # Setup
    setup_directories()
    
    # Load and preprocess data
    preprocessor, df_processed, datasets = load_and_preprocess_data(
        data_dir='data', 
        level='city_hour'
    )
    
    # Prepare train-test data
    X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test = \
        prepare_train_test_data(preprocessor, df_processed)
    
    # Train all models
    trainer = train_all_models(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Optional: Hyperparameter tuning
    # Uncomment to enable (takes longer)
    # hyperparameter_tuning(trainer, X_train_scaled, y_train)
    
    # Select best model
    best_name, best_model, best_results = trainer.select_best_model()
    
    # Generate visualizations
    generate_visualizations(trainer, X_test, y_test, X_train)
    
    # Save predictions
    save_predictions(trainer, X_test_scaled, y_test, df_processed)
    
    # Save models
    trainer.save_models(output_dir='models')
    
    # Generate summary report
    generate_summary_report(trainer, preprocessor, df_processed)
    
    print("\n" + "="*80)
    print("[OK] TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated outputs:")
    print("  - models/ - Trained model files")
    print("  - outputs/ - Predictions and metrics")
    print("  - plots/ - Visualization charts")
    print("\nTo launch the Streamlit dashboard, run:")
    print("  streamlit run main.py")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()