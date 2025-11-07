"""
Air Quality Index Prediction System
A comprehensive system for predicting AQI using meteorological data and machine learning.
"""

__version__ = "1.0.0"
__author__ = "Ashwin Rajakannan"
__email__ = "aswinraja98@gmail.com"

try:
    from .data_preprocessing import AQIPreprocessing
    from .model_trainer import AQIModelTrainer
    from .web_scraper import WeatherScraper
    
    __all__ = [
        "AQIPreprocessing",
        "AQIModelTrainer", 
        "WeatherScraper",
    ]
except ImportError:
    # Handle case where modules aren't available yet
    __all__ = []
