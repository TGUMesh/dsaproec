"""
Utility Functions for AQI Prediction System
Includes plotting, metrics, SHAP analysis, and export utilities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class MetricsCalculator:
    """
    Calculate various regression metrics for model evaluation
    """
    
    @staticmethod
    def calculate_metrics(y_true, y_pred, model_name='Model'):
        """
        Calculate RMSE, MAE, and R² metrics
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            model_name (str): Name of the model
            
        Returns:
            dict: Dictionary of metrics
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        metrics = {
            'model': model_name,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2
        }
        
        print(f"\n{model_name} Performance:")
        print(f"  RMSE: {rmse:.3f}")
        print(f"  MAE:  {mae:.3f}")
        print(f"  R²:   {r2:.3f}")
        
        return metrics
    
    @staticmethod
    def compare_models(results_dict):
        """
        Compare multiple models and rank them
        
        Args:
            results_dict (dict): Dictionary with model names as keys and metrics as values
            
        Returns:
            pd.DataFrame: Sorted comparison table
        """
        df = pd.DataFrame(results_dict).T
        df = df.sort_values('RMSE')
        df['Rank'] = range(1, len(df) + 1)
        
        return df[['Rank', 'RMSE', 'MAE', 'R²']]


class AQIVisualizer:
    """
    Visualization utilities for AQI analysis
    """
    
    def __init__(self, color_palette='viridis'):
        """
        Initialize visualizer with color palette
        
        Args:
            color_palette (str): Matplotlib/Seaborn color palette
        """
        self.color_palette = color_palette
    
    def plot_time_series(self, df, date_col, value_col, groupby_col=None, 
                        title='AQI Time Series', figsize=(14, 6)):
        """
        Plot time series of AQI values
        
        Args:
            df (pd.DataFrame): Input dataframe
            date_col (str): Date/datetime column name
            value_col (str): Value column to plot (e.g., 'AQI')
            groupby_col (str): Optional column to group by
            title (str): Plot title
            figsize (tuple): Figure size
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        if groupby_col:
            for name, group in df.groupby(groupby_col):
                ax.plot(group[date_col], group[value_col], label=name, alpha=0.7)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            ax.plot(df[date_col], df[value_col], linewidth=2)
        
        ax.set_xlabel('Date')
        ax.set_ylabel(value_col)
        ax.set_title(title)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        return fig
    
    def plot_correlation_heatmap(self, df, columns=None, figsize=(12, 10), 
                                title='Pollutant Correlation Heatmap'):
        """
        Plot correlation heatmap for pollutants and AQI
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to include (if None, use all numeric)
            figsize (tuple): Figure size
            title (str): Plot title
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        corr_matrix = df[columns].corr()
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap=self.color_palette,
                   center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_feature_importance(self, feature_names, importance_values, 
                               top_n=20, title='Feature Importance'):
        """
        Plot feature importance as horizontal bar chart
        
        Args:
            feature_names (list): List of feature names
            importance_values (array): Importance values
            top_n (int): Number of top features to show
            title (str): Plot title
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        # Create dataframe and sort
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_values
        }).sort_values('importance', ascending=False).head(top_n)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(len(importance_df)), importance_df['importance'], 
               color=plt.cm.viridis(np.linspace(0, 1, len(importance_df))))
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'])
        ax.set_xlabel('Importance')
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        
        return fig
    
    def plot_predictions_vs_actual(self, y_true, y_pred, title='Predictions vs Actual'):
        """
        Create scatter plot of predictions vs actual values
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            title (str): Plot title
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=30)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        ax.set_xlabel('Actual AQI', fontsize=12)
        ax.set_ylabel('Predicted AQI', fontsize=12)
        ax.set_title(f'{title}\nRMSE: {rmse:.2f}, R²: {r2:.3f}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return fig
    
    def plot_residuals(self, y_true, y_pred, title='Residual Plot'):
        """
        Plot residuals to check for patterns
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            title (str): Plot title
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5, s=30)
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted AQI')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residuals vs Predicted')
        axes[0].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Residual Distribution')
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1].grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig
    
    def plot_interactive_timeseries(self, df, date_col, value_col, 
                                   pred_col=None, title='AQI Time Series'):
        """
        Create interactive time series plot using Plotly
        
        Args:
            df (pd.DataFrame): Input dataframe
            date_col (str): Date column name
            value_col (str): Actual value column
            pred_col (str): Predicted value column (optional)
            title (str): Plot title
            
        Returns:
            plotly.graph_objects.Figure: Interactive figure
        """
        fig = go.Figure()
        
        # Actual values
        fig.add_trace(go.Scatter(
            x=df[date_col],
            y=df[value_col],
            mode='lines',
            name='Actual AQI',
            line=dict(color='blue', width=2)
        ))
        
        # Predicted values
        if pred_col:
            fig.add_trace(go.Scatter(
                x=df[date_col],
                y=df[pred_col],
                mode='lines',
                name='Predicted AQI',
                line=dict(color='red', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='AQI',
            hovermode='x unified',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def plot_model_comparison(self, comparison_df):
        """
        Create bar chart comparing model performance
        
        Args:
            comparison_df (pd.DataFrame): DataFrame with model comparison metrics
            
        Returns:
            plotly.graph_objects.Figure: Interactive figure
        """
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('RMSE', 'MAE', 'R²')
        )
        
        models = comparison_df.index.tolist()
        
        # RMSE
        fig.add_trace(
            go.Bar(x=models, y=comparison_df['RMSE'], name='RMSE',
                  marker_color='indianred'),
            row=1, col=1
        )
        
        # MAE
        fig.add_trace(
            go.Bar(x=models, y=comparison_df['MAE'], name='MAE',
                  marker_color='lightsalmon'),
            row=1, col=2
        )
        
        # R²
        fig.add_trace(
            go.Bar(x=models, y=comparison_df['R²'], name='R²',
                  marker_color='lightseagreen'),
            row=1, col=3
        )
        
        fig.update_xaxes(tickangle=45)
        fig.update_layout(
            title_text='Model Performance Comparison',
            showlegend=False,
            height=400
        )
        
        return fig


class SHAPAnalyzer:
    """
    SHAP (SHapley Additive exPlanations) analysis utilities
    """
    
    def __init__(self, model, X_train):
        """
        Initialize SHAP analyzer
        
        Args:
            model: Trained model
            X_train (pd.DataFrame): Training data for background
        """
        try:
            import shap
            self.shap = shap
            self.model = model
            self.X_train = X_train
            self.explainer = None
            self.shap_values = None
        except ImportError:
            print("Warning: SHAP not installed. Install with: pip install shap")
            self.shap = None
    
    def calculate_shap_values(self, X_test, sample_size=100):
        """
        Calculate SHAP values for test set
        
        Args:
            X_test (pd.DataFrame): Test data
            sample_size (int): Number of samples for background
            
        Returns:
            numpy.ndarray: SHAP values
        """
        if self.shap is None:
            print("SHAP not available")
            return None
        
        print("Calculating SHAP values...")
        
        # Sample background data
        background = self.X_train.sample(n=min(sample_size, len(self.X_train)), 
                                        random_state=42)
        
        # Create explainer based on model type
        try:
            self.explainer = self.shap.TreeExplainer(self.model)
            self.shap_values = self.explainer.shap_values(X_test)
        except:
            self.explainer = self.shap.KernelExplainer(self.model.predict, background)
            self.shap_values = self.explainer.shap_values(X_test)
        
        print("✓ SHAP values calculated")
        return self.shap_values
    
    def plot_summary(self, X_test, max_display=20):
        """
        Create SHAP summary plot
        
        Args:
            X_test (pd.DataFrame): Test data
            max_display (int): Maximum features to display
        """
        if self.shap_values is None:
            print("Calculate SHAP values first")
            return
        
        self.shap.summary_plot(self.shap_values, X_test, max_display=max_display)
    
    def plot_feature_importance(self, X_test):
        """
        Create SHAP feature importance plot
        
        Args:
            X_test (pd.DataFrame): Test data
        """
        if self.shap_values is None:
            print("Calculate SHAP values first")
            return
        
        self.shap.summary_plot(self.shap_values, X_test, plot_type="bar")


class DataExporter:
    """
    Export predictions and analysis results
    """
    
    @staticmethod
    def export_predictions(df, y_pred, output_path='predictions.csv'):
        """
        Export predictions to CSV
        
        Args:
            df (pd.DataFrame): Original dataframe
            y_pred (array-like): Predictions
            output_path (str): Output file path
        """
        df_export = df.copy()
        df_export['Predicted_AQI'] = y_pred
        df_export.to_csv(output_path, index=False)
        print(f"✓ Predictions exported to {output_path}")
    
    @staticmethod
    def export_metrics(metrics_dict, output_path='model_metrics.csv'):
        """
        Export model metrics to CSV
        
        Args:
            metrics_dict (dict): Dictionary of metrics
            output_path (str): Output file path
        """
        df_metrics = pd.DataFrame(metrics_dict).T
        df_metrics.to_csv(output_path)
        print(f"✓ Metrics exported to {output_path}")
    
    @staticmethod
    def export_to_excel(dataframes_dict, output_path='aqi_results.xlsx'):
        """
        Export multiple dataframes to Excel with different sheets
        
        Args:
            dataframes_dict (dict): Dictionary with sheet names as keys
            output_path (str): Output file path
        """
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            for sheet_name, df in dataframes_dict.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"✓ Results exported to {output_path}")


def detect_anomalies(df, column='AQI', method='iqr', threshold=1.5):
    """
    Detect anomalies in AQI data
    
    Args:
        df (pd.DataFrame): Input dataframe
        column (str): Column to check for anomalies
        method (str): Detection method ('iqr' or 'zscore')
        threshold (float): Threshold for anomaly detection
        
    Returns:
        pd.DataFrame: Dataframe with anomaly flag
    """
    df = df.copy()
    
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        df['is_anomaly'] = (df[column] < lower_bound) | (df[column] > upper_bound)
    
    elif method == 'zscore':
        from scipy import stats
        z_scores = np.abs(stats.zscore(df[column].dropna()))
        df['is_anomaly'] = False
        df.loc[df[column].notna(), 'is_anomaly'] = z_scores > threshold
    
    num_anomalies = df['is_anomaly'].sum()
    print(f"Detected {num_anomalies} anomalies ({num_anomalies/len(df)*100:.2f}%)")
    
    return df


def main():
    """
    Example usage of utility functions
    """
    print("AQI Prediction Utilities Module")
    print("Import this module to use visualization and analysis tools")


if __name__ == "__main__":
    main()