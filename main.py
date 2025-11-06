"""
Streamlit Dashboard for AQI Prediction System
Interactive web application for air quality forecasting
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import joblib
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import AQIDataPreprocessor
from model_train import AQIModelTrainer
from utils import AQIVisualizer, MetricsCalculator, DataExporter, detect_anomalies

# Page configuration
st.set_page_config(
    page_title="AQI Prediction System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stAlert {
        background-color: #d4edda;
        border-color: #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """
    Load and cache datasets
    """
    try:
        preprocessor = AQIDataPreprocessor(random_state=42)
        datasets = preprocessor.load_datasets(
            stations_path='data/stations.csv',
            stations_hour_path='data/station_hour.csv',
            station_day_path='data/station_day.csv',
            city_hour_path='data/city_hour.csv',
            city_day_path='data/city_day.csv'
        )
        return datasets, preprocessor
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None


@st.cache_data
def preprocess_data(_preprocessor, datasets, level='city_hour'):
    """
    Preprocess data and return processed dataframe
    """
    try:
        df_processed = _preprocessor.preprocess_pipeline(
            datasets, 
            level=level,
            create_time_features=True,
            create_lags=True,
            create_rolling=True
        )
        return df_processed
    except Exception as e:
        st.error(f"Error preprocessing data: {str(e)}")
        return None


@st.cache_resource
def train_models(_preprocessor, df_processed):
    """
    Train all models and cache results
    """
    try:
        # Prepare train-test split
        X_train, X_test, y_train, y_test = _preprocessor.prepare_train_test_split(
            df_processed, 
            target_col='AQI',
            test_size=0.2,
            temporal_split=True
        )
        
        # Scale features
        X_train_scaled, X_test_scaled = _preprocessor.scale_features(X_train, X_test)
        
        # Train models
        trainer = AQIModelTrainer(random_state=42)
        
        with st.spinner("Training baseline models..."):
            trainer.train_baseline_models(X_train_scaled, y_train, X_test_scaled, y_test)
        
        with st.spinner("Training advanced models..."):
            trainer.train_advanced_models(X_train_scaled, y_train, X_test_scaled, y_test)
        
        # Create ensemble
        with st.spinner("Creating ensemble model..."):
            trainer.create_ensemble_model(X_test_scaled, y_test)
        
        # Select best model
        best_name, best_model, best_results = trainer.select_best_model()
        
        return trainer, X_train_scaled, X_test_scaled, y_train, y_test
    except Exception as e:
        st.error(f"Error training models: {str(e)}")
        return None, None, None, None, None


def main():
    """
    Main Streamlit application
    """
    # Header
    st.markdown('<p class="main-header">🌍 Air Quality Index Prediction System</p>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100.png?text=AQI+Prediction", use_column_width=True)
        st.title("⚙️ Configuration")
        
        # Data selection
        st.subheader("Data Settings")
        data_level = st.selectbox(
            "Select Data Level",
            ['city_hour', 'city_day', 'station_hour', 'station_day'],
            index=0
        )
        
        # Model selection
        st.subheader("Model Settings")
        show_training = st.checkbox("Show Training Process", value=False)
        
        st.markdown("---")
        st.subheader("About")
        st.info("""
        This dashboard provides:
        - Real-time AQI predictions
        - Multiple ML model comparison
        - Interactive visualizations
        - Explainable AI insights
        - Data export capabilities
        """)
    
    # Main content
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", "🎯 Predictions", "📈 Model Comparison", 
        "🔍 Analysis", "💾 Export"
    ])
    
    # Load data
    datasets, preprocessor = load_data()
    
    if datasets is None:
        st.error("Failed to load datasets. Please check data files.")
        return
    
    # Overview Tab
    with tab1:
        st.header("📊 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Stations", len(datasets['stations']))
        with col2:
            st.metric("Total Records", f"{len(datasets['stations_hour']):,}")
        with col3:
            st.metric("Cities", datasets['stations']['City'].nunique())
        with col4:
            st.metric("Data Level", data_level.replace('_', ' ').title())
        
        st.markdown("---")
        
        # Data preview
        st.subheader("Data Preview")
        preview_dataset = st.selectbox(
            "Select dataset to preview",
            list(datasets.keys())
        )
        st.dataframe(datasets[preview_dataset].head(100), use_container_width=True)
        
        # Basic statistics
        st.subheader("Basic Statistics")
        if 'AQI' in datasets[preview_dataset].columns:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**AQI Statistics**")
                st.write(datasets[preview_dataset]['AQI'].describe())
            with col2:
                # AQI distribution
                fig = px.histogram(
                    datasets[preview_dataset], 
                    x='AQI', 
                    nbins=50,
                    title='AQI Distribution'
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Predictions Tab
    with tab2:
        st.header("🎯 AQI Predictions")
        
        # Preprocess data
        with st.spinner("Preprocessing data..."):
            df_processed = preprocess_data(preprocessor, datasets, level=data_level)
        
        if df_processed is None:
            st.error("Failed to preprocess data.")
            return
        
        # Train models
        trainer, X_train, X_test, y_train, y_test = train_models(preprocessor, df_processed)
        
        if trainer is None:
            st.error("Failed to train models.")
            return
        
        st.success("✓ Models trained successfully!")
        
        # Selection interface
        col1, col2 = st.columns(2)
        
        with col1:
            if 'City' in df_processed.columns:
                cities = df_processed['City'].unique()
                # Decode if encoded
                if preprocessor.label_encoders.get('City'):
                    cities_decoded = preprocessor.label_encoders['City'].inverse_transform(cities)
                    selected_city = st.selectbox("Select City", cities_decoded)
                else:
                    selected_city = st.selectbox("Select City", cities)
        
        with col2:
            prediction_horizon = st.slider(
                "Prediction Horizon (hours)",
                min_value=1,
                max_value=168,
                value=24
            )
        
        # Make predictions
        if st.button("Generate Predictions", type="primary"):
            with st.spinner("Generating predictions..."):
                best_model = trainer.models[trainer.best_model_name]
                predictions = best_model.predict(X_test)
                
                # Create results dataframe
                results_df = pd.DataFrame({
                    'Actual_AQI': y_test.values,
                    'Predicted_AQI': predictions
                })
                
                # Add timestamps if available
                if 'Datetime' in df_processed.columns:
                    test_dates = df_processed['Datetime'].iloc[-len(y_test):].reset_index(drop=True)
                    results_df['Datetime'] = test_dates
                
                # Visualize predictions
                st.subheader("Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    rmse = np.sqrt(np.mean((results_df['Actual_AQI'] - results_df['Predicted_AQI'])**2))
                    st.metric("RMSE", f"{rmse:.2f}")
                with col2:
                    mae = np.mean(np.abs(results_df['Actual_AQI'] - results_df['Predicted_AQI']))
                    st.metric("MAE", f"{mae:.2f}")
                with col3:
                    from sklearn.metrics import r2_score
                    r2 = r2_score(results_df['Actual_AQI'], results_df['Predicted_AQI'])
                    st.metric("R² Score", f"{r2:.3f}")
                
                # Time series plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=results_df['Actual_AQI'],
                    mode='lines',
                    name='Actual AQI',
                    line=dict(color='blue', width=2)
                ))
                fig.add_trace(go.Scatter(
                    y=results_df['Predicted_AQI'],
                    mode='lines',
                    name='Predicted AQI',
                    line=dict(color='red', width=2, dash='dash')
                ))
                fig.update_layout(
                    title='AQI: Actual vs Predicted',
                    xaxis_title='Time',
                    yaxis_title='AQI',
                    hovermode='x unified',
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Scatter plot
                fig2 = px.scatter(
                    results_df, 
                    x='Actual_AQI', 
                    y='Predicted_AQI',
                    title='Prediction Accuracy',
                    trendline='ols'
                )
                fig2.add_shape(
                    type='line',
                    x0=results_df['Actual_AQI'].min(),
                    y0=results_df['Actual_AQI'].min(),
                    x1=results_df['Actual_AQI'].max(),
                    y1=results_df['Actual_AQI'].max(),
                    line=dict(color='red', dash='dash')
                )
                st.plotly_chart(fig2, use_container_width=True)
    
    # Model Comparison Tab
    with tab3:
        st.header("📈 Model Performance Comparison")
        
        # Ensure models are trained
        if 'trainer' not in locals():
            with st.spinner("Training models for comparison..."):
                df_processed = preprocess_data(preprocessor, datasets, level=data_level)
                trainer, X_train, X_test, y_train, y_test = train_models(preprocessor, df_processed)
        
        if trainer is not None:
            # Create comparison dataframe
            comparison_data = []
            for name, results in trainer.results.items():
                comparison_data.append({
                    'Model': name,
                    'RMSE': results['test_rmse'],
                    'MAE': results['test_mae'],
                    'R²': results['test_r2']
                })
            
            comparison_df = pd.DataFrame(comparison_data).sort_values('RMSE')
            
            # Display table
            st.subheader("Performance Metrics")
            st.dataframe(
                comparison_df.style.highlight_min(subset=['RMSE', 'MAE'], color='lightgreen')
                                   .highlight_max(subset=['R²'], color='lightgreen'),
                use_container_width=True
            )
            
            # Bar charts
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(
                    comparison_df, 
                    x='Model', 
                    y='RMSE',
                    title='RMSE Comparison',
                    color='RMSE',
                    color_continuous_scale='Reds_r'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(
                    comparison_df, 
                    x='Model', 
                    y='R²',
                    title='R² Score Comparison',
                    color='R²',
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance (for tree-based models)
            st.subheader("Feature Importance")
            selected_model = st.selectbox(
                "Select model for feature importance",
                ['Random_Forest', 'XGBoost', 'LightGBM', 'CatBoost']
            )
            
            if selected_model in trainer.models:
                model = trainer.models[selected_model]
                if hasattr(model, 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'Feature': X_train.columns,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False).head(20)
                    
                    fig = px.bar(
                        importance_df,
                        x='Importance',
                        y='Feature',
                        orientation='h',
                        title=f'{selected_model} - Top 20 Features'
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    # Analysis Tab
    with tab4:
        st.header("🔍 Data Analysis & Insights")
        
        df_processed = preprocess_data(preprocessor, datasets, level=data_level)
        
        if df_processed is not None:
            # Anomaly detection
            st.subheader("Anomaly Detection")
            
            anomaly_method = st.radio(
                "Detection Method",
                ['iqr', 'zscore'],
                horizontal=True
            )
            
            df_anomaly = detect_anomalies(df_processed, column='AQI', method=anomaly_method)
            
            num_anomalies = df_anomaly['is_anomaly'].sum()
            st.warning(f"Detected {num_anomalies} anomalies ({num_anomalies/len(df_anomaly)*100:.2f}%)")
            
            # Plot anomalies
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=df_anomaly[~df_anomaly['is_anomaly']]['AQI'],
                mode='markers',
                name='Normal',
                marker=dict(color='blue', size=3)
            ))
            fig.add_trace(go.Scatter(
                y=df_anomaly[df_anomaly['is_anomaly']]['AQI'],
                mode='markers',
                name='Anomaly',
                marker=dict(color='red', size=8, symbol='x')
            ))
            fig.update_layout(title='AQI Anomaly Detection', height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Correlation analysis
            st.subheader("Pollutant Correlation Analysis")
            
            pollutant_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']
            available_cols = [col for col in pollutant_cols if col in df_processed.columns]
            
            if len(available_cols) > 1:
                corr_matrix = df_processed[available_cols].corr()
                
                fig = px.imshow(
                    corr_matrix,
                    text_auto='.2f',
                    aspect='auto',
                    color_continuous_scale='RdBu_r',
                    title='Pollutant Correlation Matrix'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Temporal patterns
            st.subheader("Temporal Patterns")
            
            if 'month' in df_processed.columns:
                monthly_avg = df_processed.groupby('month')['AQI'].mean().reset_index()
                
                fig = px.line(
                    monthly_avg,
                    x='month',
                    y='AQI',
                    title='Average AQI by Month',
                    markers=True
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Export Tab
    with tab5:
        st.header("💾 Export Results")
        
        st.info("Export predictions, model metrics, and analysis results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Export Predictions")
            if st.button("Export to CSV"):
                if 'results_df' in locals():
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"aqi_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("Please generate predictions first")
        
        with col2:
            st.subheader("Export Model Metrics")
            if st.button("Export Metrics"):
                if 'comparison_df' in locals():
                    csv = comparison_df.to_csv(index=False)
                    st.download_button(
                        label="Download Metrics",
                        data=csv,
                        file_name=f"model_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("Please train models first")
        
        st.markdown("---")
        
        st.subheader("Generate Report")
        if st.button("Generate PDF Report", type="primary"):
            st.info("📄 Report generation feature coming soon!")


if __name__ == "__main__":
    main()