"""
Model Training Module for AQI Prediction
Includes multiple ML models, hyperparameter tuning, and ensemble methods
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available. CatBoost model will be disabled.")
import joblib
import warnings
warnings.filterwarnings('ignore')

# Try to import deep learning libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. LSTM/GRU models will be disabled.")


class AQIModelTrainer:
    """
    Comprehensive model training pipeline for AQI prediction
    """
    
    def __init__(self, random_state=42):
        """
        Initialize model trainer
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        
    def train_baseline_models(self, X_train, y_train, X_test, y_test):
        """
        Train baseline models: Linear Regression, Random Forest, XGBoost
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            
        Returns:
            dict: Dictionary of trained models and their scores
        """
        print("\n" + "="*60)
        print("TRAINING BASELINE MODELS")
        print("="*60 + "\n")
        
        baseline_models = {
            'Linear_Regression': LinearRegression(),
            'Ridge_Regression': Ridge(alpha=1.0, random_state=self.random_state),
            'Random_Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'XGBoost': XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1
            )
        }
        
        for name, model in baseline_models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            
            # Predictions
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            
            # Calculate metrics
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
            test_mae = mean_absolute_error(y_test, test_pred)
            test_r2 = r2_score(y_test, test_pred)
            
            self.models[name] = model
            self.results[name] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'predictions': test_pred
            }
            
            print(f"  Train RMSE: {train_rmse:.3f}")
            print(f"  Test RMSE:  {test_rmse:.3f}")
            print(f"  Test MAE:   {test_mae:.3f}")
            print(f"  Test R²:    {test_r2:.3f}\n")
        
        return self.results
    
    def train_advanced_models(self, X_train, y_train, X_test, y_test):
        """
        Train advanced models: LightGBM, CatBoost
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            
        Returns:
            dict: Dictionary of trained models and their scores
        """
        print("\n" + "="*60)
        print("TRAINING ADVANCED MODELS")
        print("="*60 + "\n")
        
        advanced_models = {
            'LightGBM': LGBMRegressor(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.random_state,
                verbose=-1
            ),
            'Gradient_Boosting': GradientBoostingRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                random_state=self.random_state
            )
        }

        if CATBOOST_AVAILABLE:
            advanced_models['CatBoost'] = CatBoostRegressor(
                iterations=200,
                depth=8,
                learning_rate=0.05,
                random_state=self.random_state,
                verbose=False
            )
        
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        for name, model in advanced_models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
            test_mae = mean_absolute_error(y_test, test_pred)
            test_r2 = r2_score(y_test, test_pred)
            
            self.models[name] = model
            self.results[name] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'predictions': test_pred
            }
            
            print(f"  Train RMSE: {train_rmse:.3f}")
            print(f"  Test RMSE:  {test_rmse:.3f}")
            print(f"  Test MAE:   {test_mae:.3f}")
            print(f"  Test R²:    {test_r2:.3f}\n")
        
        return self.results
    
    def train_lstm_model(self, X_train, y_train, X_test, y_test, 
                        sequence_length=24, epochs=50, batch_size=32):
        """
        Train LSTM model for time series prediction
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            sequence_length (int): Length of input sequences
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            
        Returns:
            dict: Model results
        """
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available. Skipping LSTM training.")
            return {}
        
        print("\n" + "="*60)
        print("TRAINING LSTM MODEL")
        print("="*60 + "\n")
        
        # Reshape data for LSTM (samples, timesteps, features)
        n_features = X_train.shape[1]
        
        # Create sequences
        def create_sequences(X, y, seq_length):
            Xs, ys = [], []
            for i in range(len(X) - seq_length):
                Xs.append(X[i:i+seq_length])
                ys.append(y[i+seq_length])
            return np.array(Xs), np.array(ys)
        
        X_train_seq, y_train_seq = create_sequences(X_train.values, y_train.values, sequence_length)
        X_test_seq, y_test_seq = create_sequences(X_test.values, y_test.values, sequence_length)
        
        print(f"Training sequences shape: {X_train_seq.shape}")
        print(f"Test sequences shape: {X_test_seq.shape}")
        
        # Build LSTM model
        model = Sequential([
            LSTM(64, activation='relu', return_sequences=True, 
                 input_shape=(sequence_length, n_features)),
            Dropout(0.2),
            LSTM(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Callbacks
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        
        # Train model
        print("Training LSTM...")
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=0
        )
        
        # Predictions
        train_pred = model.predict(X_train_seq, verbose=0).flatten()
        test_pred = model.predict(X_test_seq, verbose=0).flatten()
        
        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        train_rmse = np.sqrt(mean_squared_error(y_train_seq, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test_seq, test_pred))
        test_mae = mean_absolute_error(y_test_seq, test_pred)
        test_r2 = r2_score(y_test_seq, test_pred)
        
        self.models['LSTM'] = model
        self.results['LSTM'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'test_r2': test_r2,
            'predictions': test_pred,
            'history': history.history
        }
        
        print(f"  Train RMSE: {train_rmse:.3f}")
        print(f"  Test RMSE:  {test_rmse:.3f}")
        print(f"  Test MAE:   {test_mae:.3f}")
        print(f"  Test R²:    {test_r2:.3f}\n")
        
        return self.results
    
    def create_ensemble_model(self, X_test, y_test, model_names=None, weights=None):
        """
        Create weighted ensemble of multiple models
        
        Args:
            X_test: Test features
            y_test: Test target
            model_names (list): List of model names to ensemble
            weights (list): Weights for each model (if None, use equal weights)
            
        Returns:
            dict: Ensemble model results
        """
        print("\n" + "="*60)
        print("CREATING ENSEMBLE MODEL")
        print("="*60 + "\n")
        
        if model_names is None:
            # Use top 3 performing models
            sorted_models = sorted(self.results.items(), 
                                 key=lambda x: x[1]['test_rmse'])[:3]
            model_names = [name for name, _ in sorted_models]
        
        if weights is None:
            weights = [1/len(model_names)] * len(model_names)
        
        print(f"Ensemble models: {model_names}")
        print(f"Weights: {weights}")
        
        # Collect predictions
        predictions = []
        for name in model_names:
            if name in self.results:
                predictions.append(self.results[name]['predictions'])
        
        # Weighted average
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        
        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        test_rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
        test_mae = mean_absolute_error(y_test, ensemble_pred)
        test_r2 = r2_score(y_test, ensemble_pred)
        
        self.results['Ensemble'] = {
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'test_r2': test_r2,
            'predictions': ensemble_pred,
            'component_models': model_names,
            'weights': weights
        }
        
        print(f"  Test RMSE:  {test_rmse:.3f}")
        print(f"  Test MAE:   {test_mae:.3f}")
        print(f"  Test R²:    {test_r2:.3f}\n")
        
        return self.results
    
    def hyperparameter_tuning(self, X_train, y_train, model_type='XGBoost', 
                             n_iter=20, cv=5):
        """
        Perform hyperparameter tuning using RandomizedSearchCV
        
        Args:
            X_train: Training features
            y_train: Training target
            model_type (str): Type of model to tune
            n_iter (int): Number of iterations
            cv (int): Number of cross-validation folds
            
        Returns:
            object: Best model
        """
        from sklearn.model_selection import RandomizedSearchCV
        
        print(f"\nTuning hyperparameters for {model_type}...")
        
        if model_type == 'XGBoost':
            model = XGBRegressor(random_state=self.random_state, n_jobs=-1)
            param_dist = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 7, 10],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0]
            }
        elif model_type == 'LightGBM':
            model = LGBMRegressor(random_state=self.random_state, verbose=-1)
            param_dist = {
                'n_estimators': [100, 200, 300],
                'max_depth': [5, 10, 15],
                'learning_rate': [0.01, 0.05, 0.1],
                'num_leaves': [31, 50, 70],
                'min_child_samples': [20, 30, 50]
            }
        elif model_type == 'Random_Forest':
            model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
            param_dist = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        else:
            print(f"Model type {model_type} not supported for tuning")
            return None
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=cv)
        
        random_search = RandomizedSearchCV(
            model, param_dist, n_iter=n_iter,
            scoring='neg_root_mean_squared_error',
            cv=tscv, random_state=self.random_state,
            n_jobs=-1, verbose=0
        )
        
        random_search.fit(X_train, y_train)
        
        print(f"Best parameters: {random_search.best_params_}")
        print(f"Best CV RMSE: {-random_search.best_score_:.3f}")
        
        return random_search.best_estimator_
    
    def select_best_model(self):
        """
        Select the best performing model based on test RMSE
        
        Returns:
            tuple: (best_model_name, best_model, best_results)
        """
        print("\n" + "="*60)
        print("MODEL SELECTION")
        print("="*60 + "\n")
        
        # Sort by test RMSE
        sorted_results = sorted(self.results.items(), 
                               key=lambda x: x[1]['test_rmse'])
        
        print("Model Rankings (by Test RMSE):")
        print("-" * 60)
        for i, (name, results) in enumerate(sorted_results, 1):
            print(f"{i}. {name:20s} - RMSE: {results['test_rmse']:.3f}, "
                  f"MAE: {results['test_mae']:.3f}, R²: {results['test_r2']:.3f}")
        
        self.best_model_name = sorted_results[0][0]
        self.best_model = self.models.get(self.best_model_name)
        
        print(f"\n✓ Best Model: {self.best_model_name}")
        print("="*60 + "\n")
        
        return self.best_model_name, self.best_model, sorted_results[0][1]
    
    def save_models(self, output_dir='models'):
        """
        Save all trained models to disk
        
        Args:
            output_dir (str): Directory to save models
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for name, model in self.models.items():
            if name == 'LSTM' and TENSORFLOW_AVAILABLE:
                model.save(f'{output_dir}/{name}_model.h5')
            else:
                joblib.dump(model, f'{output_dir}/{name}_model.pkl')
        
        # Save results
        import json
        results_serializable = {}
        for name, result in self.results.items():
            results_serializable[name] = {
                k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in result.items() 
                if k != 'predictions' and k != 'history'
            }
        
        with open(f'{output_dir}/results.json', 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"✓ Models saved to {output_dir}/")
    
    def load_model(self, model_path):
        """
        Load a saved model
        
        Args:
            model_path (str): Path to model file
            
        Returns:
            object: Loaded model
        """
        if model_path.endswith('.h5'):
            if TENSORFLOW_AVAILABLE:
                return keras.models.load_model(model_path)
            else:
                print("TensorFlow not available")
                return None
        else:
            return joblib.load(model_path)


def main():
    """
    Example usage of AQIModelTrainer
    """
    print("AQI Model Training Module")
    print("Use this module to train and evaluate multiple ML models")


if __name__ == "__main__":
    main()