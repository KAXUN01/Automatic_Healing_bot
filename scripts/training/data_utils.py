"""
Data Loading and Preprocessing Utilities for Google Colab
This module provides utilities for loading, preprocessing, and managing datasets for the AI bot training.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import requests
import zipfile
import os
from typing import Tuple, List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """
    Data loading utilities for server monitoring datasets
    """
    
    def __init__(self, data_dir='./data/'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def download_synthetic_dataset(self, n_samples=10000, anomaly_ratio=0.15):
        """
        Generate and save synthetic server monitoring dataset
        
        Args:
            n_samples (int): Number of samples to generate
            anomaly_ratio (float): Ratio of anomalous samples
            
        Returns:
            str: Path to saved dataset
        """
        print("Generating synthetic server monitoring dataset...")
        
        np.random.seed(42)
        data = []
        labels = []
        timestamps = []
        
        # Generate time series data
        start_time = pd.Timestamp('2024-01-01 00:00:00')
        
        for i in range(n_samples):
            timestamp = start_time + pd.Timedelta(minutes=i*5)  # 5-minute intervals
            
            # Generate normal server metrics
            if np.random.random() > anomaly_ratio:
                # Normal behavior
                cpu = np.random.normal(45, 15)
                memory = np.random.normal(60, 20)
                disk = np.random.normal(40, 10)
                network_in = np.random.exponential(50)
                network_out = np.random.exponential(30)
                response_time = np.random.exponential(200)
                connections = np.random.poisson(50)
                error_rate = np.random.beta(2, 98)
                load_avg = np.random.gamma(2, 0.5)
                temperature = np.random.normal(55, 10)
                label = 0
            else:
                # Anomalous behavior
                cpu = np.random.normal(85, 10)
                memory = np.random.normal(90, 8)
                disk = np.random.normal(85, 10)
                network_in = np.random.exponential(200)
                network_out = np.random.exponential(150)
                response_time = np.random.exponential(2000)
                connections = np.random.poisson(200)
                error_rate = np.random.beta(20, 80)
                load_avg = np.random.gamma(5, 1)
                temperature = np.random.normal(75, 5)
                label = 1
            
            # Keep values within bounds
            cpu = np.clip(cpu, 0, 100)
            memory = np.clip(memory, 0, 100)
            disk = np.clip(disk, 0, 100)
            response_time = np.clip(response_time, 0, 5000)
            temperature = np.clip(temperature, 30, 85)
            
            data.append([
                cpu, memory, disk, network_in, network_out,
                response_time, connections, error_rate, load_avg, temperature
            ])
            labels.append(label)
            timestamps.append(timestamp)
        
        # Create DataFrame
        columns = [
            'cpu_usage', 'memory_usage', 'disk_usage', 'network_in', 'network_out',
            'response_time', 'connections', 'error_rate', 'load_avg', 'temperature'
        ]
        
        df = pd.DataFrame(data, columns=columns)
        df['timestamp'] = timestamps
        df['anomaly'] = labels
        
        # Save dataset
        filepath = os.path.join(self.data_dir, 'synthetic_server_data.csv')
        df.to_csv(filepath, index=False)
        
        print(f"Dataset saved to {filepath}")
        print(f"Shape: {df.shape}")
        print(f"Anomalies: {df['anomaly'].sum()} ({df['anomaly'].mean()*100:.1f}%)")
        
        return filepath
    
    def load_real_world_datasets(self):
        """
        Load real-world server monitoring datasets from public sources
        
        Returns:
            dict: Dictionary of loaded datasets
        """
        datasets = {}
        
        # NASA server logs dataset (if available)
        try:
            nasa_url = "https://raw.githubusercontent.com/nasa/SMAP/master/data/anomaly_data.csv"
            response = requests.get(nasa_url, timeout=10)
            if response.status_code == 200:
                nasa_data = pd.read_csv(nasa_url)
                datasets['nasa'] = nasa_data
                print("NASA dataset loaded successfully")
        except:
            print("NASA dataset not available, using synthetic data")
        
        # Yahoo Webscope dataset (if available)
        try:
            yahoo_url = "https://raw.githubusercontent.com/yahoo/egads/master/data/sample_data.csv"
            response = requests.get(yahoo_url, timeout=10)
            if response.status_code == 200:
                yahoo_data = pd.read_csv(yahoo_url)
                datasets['yahoo'] = yahoo_data
                print("Yahoo dataset loaded successfully")
        except:
            print("Yahoo dataset not available, using synthetic data")
        
        return datasets
    
    def create_time_series_dataset(self, df, sequence_length=60):
        """
        Create time series sequences from DataFrame
        
        Args:
            df (DataFrame): Input DataFrame
            sequence_length (int): Length of sequences
            
        Returns:
            tuple: (X, y) sequences and labels
        """
        feature_columns = [col for col in df.columns if col not in ['timestamp', 'anomaly']]
        X = df[feature_columns].values
        y = df['anomaly'].values
        
        X_seq, y_seq = [], []
        
        for i in range(len(X) - sequence_length + 1):
            X_seq.append(X[i:i + sequence_length])
            y_seq.append(y[i + sequence_length - 1])
        
        return np.array(X_seq), np.array(y_seq)
    
    def create_server_metrics_dataset(self, n_servers=10, n_samples=1000):
        """
        Create multi-server monitoring dataset
        
        Args:
            n_servers (int): Number of servers
            n_samples (int): Number of samples per server
            
        Returns:
            DataFrame: Multi-server dataset
        """
        print(f"Creating dataset for {n_servers} servers...")
        
        all_data = []
        
        for server_id in range(n_servers):
            # Each server has different baseline characteristics
            base_cpu = np.random.uniform(30, 60)
            base_memory = np.random.uniform(40, 70)
            base_disk = np.random.uniform(30, 50)
            
            for i in range(n_samples):
                # Generate server-specific metrics
                cpu = np.random.normal(base_cpu, 15)
                memory = np.random.normal(base_memory, 20)
                disk = np.random.normal(base_disk, 10)
                network_in = np.random.exponential(50)
                network_out = np.random.exponential(30)
                response_time = np.random.exponential(200)
                connections = np.random.poisson(50)
                error_rate = np.random.beta(2, 98)
                load_avg = np.random.gamma(2, 0.5)
                temperature = np.random.normal(55, 10)
                
                # Determine if anomaly
                is_anomaly = (
                    cpu > 85 or memory > 90 or disk > 85 or 
                    response_time > 2000 or error_rate > 0.1 or 
                    temperature > 75
                )
                
                all_data.append({
                    'server_id': f'server_{server_id:03d}',
                    'timestamp': pd.Timestamp('2024-01-01') + pd.Timedelta(minutes=i*5),
                    'cpu_usage': np.clip(cpu, 0, 100),
                    'memory_usage': np.clip(memory, 0, 100),
                    'disk_usage': np.clip(disk, 0, 100),
                    'network_in': network_in,
                    'network_out': network_out,
                    'response_time': np.clip(response_time, 0, 5000),
                    'connections': connections,
                    'error_rate': np.clip(error_rate, 0, 1),
                    'load_avg': load_avg,
                    'temperature': np.clip(temperature, 30, 85),
                    'anomaly': int(is_anomaly)
                })
        
        df = pd.DataFrame(all_data)
        
        # Save dataset
        filepath = os.path.join(self.data_dir, 'multi_server_data.csv')
        df.to_csv(filepath, index=False)
        
        print(f"Multi-server dataset saved to {filepath}")
        print(f"Shape: {df.shape}")
        print(f"Anomalies: {df['anomaly'].sum()} ({df['anomaly'].mean()*100:.1f}%)")
        
        return df

class DataPreprocessor:
    """
    Data preprocessing utilities for server monitoring data
    """
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        
    def preprocess_features(self, df, feature_columns, scaler_type='standard'):
        """
        Preprocess features with scaling and encoding
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to preprocess
            scaler_type (str): Type of scaler ('standard', 'minmax')
            
        Returns:
            DataFrame: Preprocessed DataFrame
        """
        df_processed = df.copy()
        
        # Initialize scaler
        if scaler_type == 'standard':
            scaler = StandardScaler()
        elif scaler_type == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError("scaler_type must be 'standard' or 'minmax'")
        
        # Scale features
        df_processed[feature_columns] = scaler.fit_transform(df[feature_columns])
        self.scalers['features'] = scaler
        
        return df_processed
    
    def create_rolling_features(self, df, feature_columns, windows=[5, 10, 30]):
        """
        Create rolling window features
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to create rolling features for
            windows (list): Window sizes for rolling features
            
        Returns:
            DataFrame: DataFrame with rolling features
        """
        df_rolling = df.copy()
        
        for window in windows:
            for col in feature_columns:
                # Rolling mean
                df_rolling[f'{col}_mean_{window}'] = df[col].rolling(window=window).mean()
                
                # Rolling std
                df_rolling[f'{col}_std_{window}'] = df[col].rolling(window=window).std()
                
                # Rolling max
                df_rolling[f'{col}_max_{window}'] = df[col].rolling(window=window).max()
                
                # Rolling min
                df_rolling[f'{col}_min_{window}'] = df[col].rolling(window=window).min()
        
        return df_rolling
    
    def create_lag_features(self, df, feature_columns, lags=[1, 2, 3, 5, 10]):
        """
        Create lag features
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to create lag features for
            lags (list): Lag periods
            
        Returns:
            DataFrame: DataFrame with lag features
        """
        df_lag = df.copy()
        
        for lag in lags:
            for col in feature_columns:
                df_lag[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df_lag
    
    def create_interaction_features(self, df, feature_pairs):
        """
        Create interaction features between pairs of features
        
        Args:
            df (DataFrame): Input DataFrame
            feature_pairs (list): List of (feature1, feature2) tuples
            
        Returns:
            DataFrame: DataFrame with interaction features
        """
        df_interaction = df.copy()
        
        for feat1, feat2 in feature_pairs:
            # Multiplication
            df_interaction[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
            
            # Division (with zero handling)
            df_interaction[f'{feat1}_div_{feat2}'] = np.where(
                df[feat2] != 0, df[feat1] / df[feat2], 0
            )
            
            # Difference
            df_interaction[f'{feat1}_minus_{feat2}'] = df[feat1] - df[feat2]
        
        return df_interaction
    
    def handle_missing_values(self, df, method='forward_fill'):
        """
        Handle missing values in the dataset
        
        Args:
            df (DataFrame): Input DataFrame
            method (str): Method to handle missing values
            
        Returns:
            DataFrame: DataFrame with missing values handled
        """
        df_clean = df.copy()
        
        if method == 'forward_fill':
            df_clean = df_clean.fillna(method='ffill')
        elif method == 'backward_fill':
            df_clean = df_clean.fillna(method='bfill')
        elif method == 'interpolate':
            df_clean = df_clean.interpolate()
        elif method == 'mean':
            numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_columns] = df_clean[numeric_columns].fillna(
                df_clean[numeric_columns].mean()
            )
        elif method == 'median':
            numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_columns] = df_clean[numeric_columns].fillna(
                df_clean[numeric_columns].median()
            )
        
        return df_clean
    
    def detect_outliers(self, df, feature_columns, method='iqr'):
        """
        Detect outliers in the dataset
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to check for outliers
            method (str): Method to detect outliers
            
        Returns:
            DataFrame: DataFrame with outlier information
        """
        df_outliers = df.copy()
        
        for col in feature_columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df_outliers[f'{col}_outlier'] = (
                    (df[col] < lower_bound) | (df[col] > upper_bound)
                ).astype(int)
            
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df_outliers[f'{col}_outlier'] = (z_scores > 3).astype(int)
        
        return df_outliers

class DataVisualizer:
    """
    Data visualization utilities for server monitoring data
    """
    
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        
    def plot_time_series(self, df, feature_columns, n_samples=1000):
        """
        Plot time series of server metrics
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to plot
            n_samples (int): Number of samples to plot
        """
        df_sample = df.head(n_samples)
        
        fig, axes = plt.subplots(len(feature_columns), 1, figsize=(15, 3*len(feature_columns)))
        if len(feature_columns) == 1:
            axes = [axes]
        
        for i, col in enumerate(feature_columns):
            axes[i].plot(df_sample.index, df_sample[col], alpha=0.7)
            axes[i].set_title(f'{col} Over Time')
            axes[i].set_ylabel(col)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_anomaly_distribution(self, df, feature_columns):
        """
        Plot distribution of features by anomaly status
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to plot
        """
        n_cols = 3
        n_rows = (len(feature_columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, col in enumerate(feature_columns):
            if i < len(axes):
                # Plot normal and anomaly distributions
                normal_data = df[df['anomaly'] == 0][col]
                anomaly_data = df[df['anomaly'] == 1][col]
                
                axes[i].hist(normal_data, alpha=0.7, label='Normal', bins=30, density=True)
                axes[i].hist(anomaly_data, alpha=0.7, label='Anomaly', bins=30, density=True)
                axes[i].set_title(f'{col} Distribution')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Density')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(feature_columns), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_matrix(self, df, feature_columns):
        """
        Plot correlation matrix of features
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to include in correlation matrix
        """
        corr_matrix = df[feature_columns].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f')
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.show()
    
    def plot_anomaly_timeline(self, df, feature_columns, n_samples=1000):
        """
        Plot timeline showing anomalies
        
        Args:
            df (DataFrame): Input DataFrame
            feature_columns (list): Columns to plot
            n_samples (int): Number of samples to plot
        """
        df_sample = df.head(n_samples)
        
        fig, axes = plt.subplots(len(feature_columns), 1, figsize=(15, 3*len(feature_columns)))
        if len(feature_columns) == 1:
            axes = [axes]
        
        for i, col in enumerate(feature_columns):
            # Plot normal points
            normal_mask = df_sample['anomaly'] == 0
            axes[i].scatter(df_sample[normal_mask].index, 
                           df_sample[normal_mask][col], 
                           alpha=0.6, label='Normal', s=20)
            
            # Plot anomaly points
            anomaly_mask = df_sample['anomaly'] == 1
            axes[i].scatter(df_sample[anomaly_mask].index, 
                           df_sample[anomaly_mask][col], 
                           alpha=0.8, label='Anomaly', s=30, color='red')
            
            axes[i].set_title(f'{col} Timeline with Anomalies')
            axes[i].set_ylabel(col)
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    """
    Main function to demonstrate data utilities
    """
    print("📊 Data Loading and Preprocessing Utilities")
    print("="*60)
    
    # Initialize utilities
    loader = DataLoader()
    preprocessor = DataPreprocessor()
    visualizer = DataVisualizer()
    
    # Generate synthetic dataset
    print("\n1. Generating synthetic dataset...")
    dataset_path = loader.download_synthetic_dataset(n_samples=5000, anomaly_ratio=0.15)
    df = pd.read_csv(dataset_path)
    
    # Create multi-server dataset
    print("\n2. Creating multi-server dataset...")
    multi_server_df = loader.create_server_metrics_dataset(n_servers=5, n_samples=1000)
    
    # Preprocess data
    print("\n3. Preprocessing data...")
    feature_columns = [col for col in df.columns if col not in ['timestamp', 'anomaly']]
    
    # Handle missing values
    df_clean = preprocessor.handle_missing_values(df)
    
    # Create rolling features
    df_rolling = preprocessor.create_rolling_features(df_clean, feature_columns[:5])
    
    # Create lag features
    df_lag = preprocessor.create_lag_features(df_clean, feature_columns[:5])
    
    # Create interaction features
    interaction_pairs = [('cpu_usage', 'memory_usage'), ('cpu_usage', 'response_time')]
    df_interaction = preprocessor.create_interaction_features(df_clean, interaction_pairs)
    
    # Visualize data
    print("\n4. Visualizing data...")
    visualizer.plot_anomaly_distribution(df, feature_columns[:6])
    visualizer.plot_correlation_matrix(df, feature_columns)
    visualizer.plot_anomaly_timeline(df, feature_columns[:3], n_samples=500)
    
    print("\n✅ Data utilities demonstration completed!")
    print("Ready for model training!")

if __name__ == "__main__":
    main()
