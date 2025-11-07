"""
Main entry point for Air Quality Index Prediction System

This module serves as the main entry point for training models and running the application.
Based on the template from vneogi199/Air-Quality-Index-Prediction-using-Python
"""

import os
import sys
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from data_preprocessing import AQIPreprocessing
    from model_trainer import AQIModelTrainer
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Creating sample data without full ML pipeline...")


def main():
    """Main function to train models and prepare the system."""
    print("🌤️  Air Quality Index Prediction System")
    print("="*50)
    
    # Check if data directory exists
    data_dir = Path(__file__).parent / 'data'
    if not data_dir.exists():
        print("📁 Creating data directory...")
        data_dir.mkdir(exist_ok=True)
    
    # Check if sample data exists
    processed_file = data_dir / 'processed_aqi_data.csv'
    
    if not processed_file.exists():
        print("📊 Generating sample AQI data...")
        # Create basic sample data if modules aren't available
        import pandas as pd
        import numpy as np
        
        np.random.seed(42)
        n_samples = 1000
        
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
        
        df.to_csv(processed_file, index=False)
        print(f"✅ Sample data saved to: {processed_file}")
    else:
        print(f"📄 Using existing data from: {processed_file}")
    
    print("\n🚀 System ready! You can now:")
    print("1. Run the Flask API: python app.py")
    print("2. Access the web interface at: http://localhost:5000/web")
    
    return True


if __name__ == '__main__':
    success = main()
    if success:
        print("\n✅ Setup completed successfully!")
    else:
        print("\n❌ Setup failed!")
        sys.exit(1)
