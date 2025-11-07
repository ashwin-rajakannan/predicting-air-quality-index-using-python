"""
Data Preprocessing Module for Air Quality Index Prediction
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import logging

class AQIPreprocessing:
    """Class for handling AQI data preprocessing tasks."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.feature_columns = ['T', 'TM', 'Tm', 'H', 'PP', 'VV', 'V', 'VM']
        self.target_column = 'PM2.5'
    
    def create_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create sample AQI data for testing."""
        np.random.seed(42)
        
        data = {
            'T': np.random.normal(25, 8, n_samples),
            'TM': np.random.normal(32, 10, n_samples),
            'Tm': np.random.normal(18, 6, n_samples),
            'H': np.random.uniform(20, 95, n_samples),
            'PP': np.random.exponential(2, n_samples),
            'VV': np.random.uniform(1, 25, n_samples),
            'V': np.random.uniform(5, 30, n_samples),
            'VM': np.random.uniform(10, 50, n_samples),
        }
        
        # Ensure logical relationships
        for i in range(n_samples):
            if data['TM'][i] < data['T'][i]:
                data['TM'][i] = data['T'][i] + np.random.uniform(2, 8)
            if data['Tm'][i] > data['T'][i]:
                data['Tm'][i] = data['T'][i] - np.random.uniform(2, 8)
            if data['VM'][i] < data['V'][i]:
                data['VM'][i] = data['V'][i] + np.random.uniform(5, 15)
        
        df = pd.DataFrame(data)
        
        # Generate PM2.5 based on weather conditions
        pm25 = (
            50 +
            (35 - df['T']) * 0.5 +
            (df['H'] - 50) * 0.2 +
            (10 - df['VV']) * 2 +
            (15 - df['V']) * 0.8 +
            df['PP'] * (-1.5) +
            np.random.normal(0, 10, n_samples)
        )
        
        df['PM2.5'] = np.clip(pm25, 5, 400)
        
        return df
    
    def load_aqi_data(self, file_path: str) -> pd.DataFrame:
        """Load AQI data from CSV file."""
        return pd.read_csv(file_path)
    
    def split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Split DataFrame into features and target."""
        X = df[self.feature_columns].copy()
        y = df[self.target_column].copy()
        return X, y
