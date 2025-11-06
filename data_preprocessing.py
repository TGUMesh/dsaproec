"""
Data Preprocessing Module for AQI Prediction System
Handles data loading, cleaning, merging, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings('ignore')

class AQIDataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for air quality datasets
    """
    
    def __init__(self, random_state=42):
        """
        Initialize preprocessor with random state for reproducibility
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.pollutant_columns = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 
                                 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 
                                 'Toluene', 'Xylene']
        np.random.seed(random_state)
        
    def load_datasets(self, stations_path, stations_hour_path, station_day_path,
                     city_hour_path, city_day_path):
        """
        Load all datasets from CSV files
        
        Args:
            stations_path (str): Path to stations.csv
            stations_hour_path (str): Path to stations_hour.csv
            station_day_path (str): Path to station_day.csv
            city_hour_path (str): Path to city_hour.csv
            city_day_path (str): Path to city_day.csv
            
        Returns:
            dict: Dictionary containing all loaded dataframes
        """
        print("Loading datasets...")
        
        datasets = {
            'stations': pd.read_csv(stations_path),
            'stations_hour': pd.read_csv(stations_hour_path),
            'station_day': pd.read_csv(station_day_path),
            'city_hour': pd.read_csv(city_hour_path),
            'city_day': pd.read_csv(city_day_path)
        }
        
        print(f"[OK] Loaded {len(datasets)} datasets successfully")
        for name, df in datasets.items():
            print(f"  - {name}: {df.shape[0]} rows, {df.shape[1]} columns")
        
        return datasets
    
    def parse_datetime(self, df, datetime_col='Datetime', date_col='Date'):
        """
        Parse datetime columns and create time-based features
        
        Args:
            df (pd.DataFrame): Input dataframe
            datetime_col (str): Name of datetime column
            date_col (str): Name of date column
            
        Returns:
            pd.DataFrame: Dataframe with parsed datetime and new features
        """
        df = df.copy()
        
        # Parse datetime or date column
        if datetime_col in df.columns:
            df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
            df['hour'] = df[datetime_col].dt.hour
            df['dayofweek'] = df[datetime_col].dt.dayofweek
            df['day'] = df[datetime_col].dt.day
            df['month'] = df[datetime_col].dt.month
            df['year'] = df[datetime_col].dt.year
            df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        elif date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df['dayofweek'] = df[date_col].dt.dayofweek
            df['day'] = df[date_col].dt.day
            df['month'] = df[date_col].dt.month
            df['year'] = df[date_col].dt.year
            df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        
        # Create season feature
        if 'month' in df.columns:
            df['season'] = df['month'].apply(self._get_season)
        
        return df
    
    def _get_season(self, month):
        """
        Map month to season
        
        Args:
            month (int): Month number (1-12)
            
        Returns:
            int: Season code (0-3)
        """
        if month in [12, 1, 2]:
            return 0  # Winter
        elif month in [3, 4, 5]:
            return 1  # Spring
        elif month in [6, 7, 8]:
            return 2  # Summer
        else:
            return 3  # Fall
    
    def handle_missing_values(self, df, method='knn', n_neighbors=5):
        """
        Handle missing values using various imputation methods
        
        Args:
            df (pd.DataFrame): Input dataframe
            method (str): Imputation method ('knn', 'interpolate', 'forward_fill')
            n_neighbors (int): Number of neighbors for KNN imputation
            
        Returns:
            pd.DataFrame: Dataframe with imputed values
        """
        df = df.copy()
        
        # Identify numeric columns with missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        missing_cols = [col for col in numeric_cols if df[col].isnull().any()]
        
        if not missing_cols:
            print("[OK] No missing values found")
            return df
        
        print(f"Handling missing values in {len(missing_cols)} columns using {method}...")
        
        if method == 'knn':
            imputer = KNNImputer(n_neighbors=n_neighbors)
            df[missing_cols] = imputer.fit_transform(df[missing_cols])
        elif method == 'interpolate':
            df[missing_cols] = df[missing_cols].interpolate(method='linear', limit_direction='both')
        elif method == 'forward_fill':
            df[missing_cols] = df[missing_cols].fillna(method='ffill').fillna(method='bfill')
        
        print(f"[OK] Imputed missing values successfully")
        return df
    
    def encode_categorical(self, df, categorical_cols):
        """
        Encode categorical variables using label encoding
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (list): List of categorical column names
            
        Returns:
            pd.DataFrame: Dataframe with encoded categorical variables
        """
        df = df.copy()
        
        for col in categorical_cols:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def create_lag_features(self, df, target_col='AQI', lags=[1, 2, 3, 6, 12, 24], 
                           groupby_cols=None):
        """
        Create lag features for time series modeling
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Target column to create lags for
            lags (list): List of lag periods
            groupby_cols (list): Columns to group by before creating lags
            
        Returns:
            pd.DataFrame: Dataframe with lag features
        """
        df = df.copy()
        
        if groupby_cols:
            for lag in lags:
                df[f'{target_col}_lag_{lag}'] = df.groupby(groupby_cols)[target_col].shift(lag)
        else:
            for lag in lags:
                df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        return df
    
    def create_rolling_features(self, df, target_col='AQI', windows=[3, 6, 12, 24],
                               groupby_cols=None):
        """
        Create rolling window statistics
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Target column for rolling features
            windows (list): List of window sizes
            groupby_cols (list): Columns to group by
            
        Returns:
            pd.DataFrame: Dataframe with rolling features
        """
        df = df.copy()
        
        for window in windows:
            if groupby_cols:
                df[f'{target_col}_rolling_mean_{window}'] = \
                    df.groupby(groupby_cols)[target_col].transform(
                        lambda x: x.rolling(window=window, min_periods=1).mean())
                df[f'{target_col}_rolling_std_{window}'] = \
                    df.groupby(groupby_cols)[target_col].transform(
                        lambda x: x.rolling(window=window, min_periods=1).std())
            else:
                df[f'{target_col}_rolling_mean_{window}'] = \
                    df[target_col].rolling(window=window, min_periods=1).mean()
                df[f'{target_col}_rolling_std_{window}'] = \
                    df[target_col].rolling(window=window, min_periods=1).std()
        
        return df
    
    def merge_datasets(self, datasets, level='station_hour'):
        """
        Merge datasets based on specified level
        
        Args:
            datasets (dict): Dictionary of dataframes
            level (str): Merge level ('station_hour', 'station_day', 'city_hour', 'city_day')
            
        Returns:
            pd.DataFrame: Merged dataframe
        """
        print(f"Merging datasets at {level} level...")
        
        if level == 'station_hour':
            df = datasets['stations_hour'].merge(
                datasets['stations'], 
                on='StationId', 
                how='left'
            )
        elif level == 'station_day':
            df = datasets['station_day'].merge(
                datasets['stations'], 
                on='StationId', 
                how='left'
            )
        elif level == 'city_hour':
            df = datasets['city_hour'].copy()
        elif level == 'city_day':
            df = datasets['city_day'].copy()
        else:
            raise ValueError(f"Invalid level: {level}")
        
        print(f"[OK] Merged dataset shape: {df.shape}")
        return df
    
    def preprocess_pipeline(self, datasets, level='station_hour', 
                           create_time_features=True,
                           create_lags=True,
                           create_rolling=True):
        """
        Complete preprocessing pipeline
        
        Args:
            datasets (dict): Dictionary of dataframes
            level (str): Processing level
            create_time_features (bool): Create time-based features
            create_lags (bool): Create lag features
            create_rolling (bool): Create rolling features
            
        Returns:
            pd.DataFrame: Fully preprocessed dataframe
        """
        print("\n" + "="*60)
        print("STARTING PREPROCESSING PIPELINE")
        print("="*60 + "\n")
        
        # Merge datasets
        df = self.merge_datasets(datasets, level)
        
        # Parse datetime
        if create_time_features:
            print("Creating time-based features...")
            if 'Datetime' in df.columns:
                df = self.parse_datetime(df, datetime_col='Datetime')
            elif 'Date' in df.columns:
                df = self.parse_datetime(df, date_col='Date')
        
        # Handle missing values
        df = self.handle_missing_values(df, method='knn')
        
        # Create lag features
        if create_lags and 'AQI' in df.columns:
            print("Creating lag features...")
            groupby_cols = ['StationId'] if 'StationId' in df.columns else ['City']
            df = self.create_lag_features(df, target_col='AQI', groupby_cols=groupby_cols)
        
        # Create rolling features
        if create_rolling and 'AQI' in df.columns:
            print("Creating rolling window features...")
            groupby_cols = ['StationId'] if 'StationId' in df.columns else ['City']
            df = self.create_rolling_features(df, target_col='AQI', groupby_cols=groupby_cols)
        
        # Encode categorical variables
        categorical_cols = ['City', 'State', 'Status', 'StationId', 'AQI_Bucket']
        categorical_cols = [col for col in categorical_cols if col in df.columns]
        if categorical_cols:
            print(f"Encoding categorical variables: {categorical_cols}")
            df = self.encode_categorical(df, categorical_cols)
        
        # Drop rows with NaN in target or critical features (from lag creation)
        initial_rows = len(df)
        df = df.dropna(subset=['AQI'])
        print(f"[OK] Dropped {initial_rows - len(df)} rows with missing target values")
        
        # Sort by datetime
        if 'Datetime' in df.columns:
            df = df.sort_values('Datetime').reset_index(drop=True)
        elif 'Date' in df.columns:
            df = df.sort_values('Date').reset_index(drop=True)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print(f"Final dataset shape: {df.shape}")
        print("="*60 + "\n")
        
        return df
    
    def scale_features(self, X_train, X_test=None, exclude_cols=None):
        """
        Scale features using StandardScaler
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame): Test features (optional)
            exclude_cols (list): Columns to exclude from scaling
            
        Returns:
            tuple: Scaled training and test sets
        """
        if exclude_cols is None:
            exclude_cols = []
        
        numeric_cols = [col for col in X_train.select_dtypes(include=[np.number]).columns 
                       if col not in exclude_cols]
        
        X_train_scaled = X_train.copy()
        X_train_scaled[numeric_cols] = self.scaler.fit_transform(X_train[numeric_cols])
        
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[numeric_cols] = self.scaler.transform(X_test[numeric_cols])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def prepare_train_test_split(self, df, target_col='AQI', test_size=0.2, 
                                temporal_split=True):
        """
        Prepare train-test split with optional temporal ordering
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Target column name
            test_size (float): Proportion of test set
            temporal_split (bool): Use temporal split (no shuffle)
            
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        # Remove datetime columns and target from features
        exclude_cols = ['Datetime', 'Date', target_col, 'AQI_Bucket']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols]
        y = df[target_col]
        
        if temporal_split:
            # Use last test_size proportion as test set
            split_idx = int(len(df) * (1 - test_size))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        else:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state
            )
        
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test


def main():
    """
    Example usage of AQIDataPreprocessor
    """
    # Initialize preprocessor
    preprocessor = AQIDataPreprocessor(random_state=42)
    
    # Example paths (replace with actual paths)
    datasets = preprocessor.load_datasets(
        stations_path='data/stations.csv',
        stations_hour_path='data/stations_hour.csv',
        station_day_path='data/station_day.csv',
        city_hour_path='data/city_hour.csv',
        city_day_path='data/city_day.csv'
    )
    
    # Preprocess data
    df_processed = preprocessor.preprocess_pipeline(
        datasets, 
        level='station_hour',
        create_time_features=True,
        create_lags=True,
        create_rolling=True
    )
    
    # Prepare train-test split
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(
        df_processed, 
        target_col='AQI',
        test_size=0.2,
        temporal_split=True
    )
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    print("\nPreprocessing completed successfully!")
    print(f"Feature columns: {X_train.shape[1]}")
    

if __name__ == "__main__":
    main()