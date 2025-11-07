"""
Weather data scraper for Air Quality Index prediction.
Implements real-time weather data collection for AQI modeling.
"""

import requests
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import time
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class WeatherScraper:
    """
    Weather data scraper for collecting environmental data.
    Supports multiple weather APIs and synthetic data generation.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_urls = {
            'openweather': 'https://api.openweathermap.org/data/2.5/weather',
            'weatherapi': 'http://api.weatherapi.com/v1/current.json'
        }
        self.session = requests.Session()
    
    def get_weather_data(self, city: str = "London", use_synthetic: bool = True) -> Dict:
        """
        Get current weather data for a city.
        Falls back to synthetic data if API is unavailable.
        """
        if not use_synthetic and self.api_key:
            try:
                return self._fetch_real_weather(city)
            except Exception as e:
                print(f"API error: {e}. Using synthetic data...")
                return self._generate_synthetic_weather(city)
        else:
            return self._generate_synthetic_weather(city)
    
    def _fetch_real_weather(self, city: str) -> Dict:
        """
        Fetch real weather data from API (OpenWeatherMap format).
        """
        params = {
            'q': city,
            'appid': self.api_key,
            'units': 'metric'
        }
        
        response = self.session.get(self.base_urls['openweather'], params=params)
        response.raise_for_status()
        data = response.json()
        
        # Extract relevant weather features
        return {
            'city': city,
            'timestamp': datetime.now().isoformat(),
            'temperature': data['main']['temp'],
            'humidity': data['main']['humidity'],
            'wind_speed': data['wind'].get('speed', 0) * 3.6,  # m/s to km/h
            'visibility': data.get('visibility', 10000) / 1000,  # m to km
            'precipitation': self._get_precipitation(data),
            'pressure': data['main']['pressure'],
            'weather_condition': data['weather'][0]['main']
        }
    
    def _get_precipitation(self, data: Dict) -> float:
        """Extract precipitation data from weather response."""
        rain = data.get('rain', {}).get('1h', 0)
        snow = data.get('snow', {}).get('1h', 0)
        return rain + snow
    
    def _generate_synthetic_weather(self, city: str) -> Dict:
        """
        Generate realistic synthetic weather data for demo purposes.
        """
        # Base values for different cities (simplified)
        city_profiles = {
            'london': {'temp_base': 12, 'humidity_base': 70},
            'delhi': {'temp_base': 28, 'humidity_base': 60},
            'beijing': {'temp_base': 15, 'humidity_base': 55},
            'los angeles': {'temp_base': 22, 'humidity_base': 50},
            'mumbai': {'temp_base': 30, 'humidity_base': 75}
        }
        
        profile = city_profiles.get(city.lower(), {'temp_base': 20, 'humidity_base': 60})
        
        # Generate realistic values with seasonal variation
        current_month = datetime.now().month
        seasonal_factor = np.sin((current_month - 6) * np.pi / 6) * 0.3
        
        temperature = profile['temp_base'] + seasonal_factor * 10 + np.random.normal(0, 5)
        humidity = profile['humidity_base'] + np.random.normal(0, 15)
        humidity = max(10, min(100, humidity))
        
        return {
            'city': city,
            'timestamp': datetime.now().isoformat(),
            'temperature': round(temperature, 1),
            'humidity': round(humidity, 1),
            'wind_speed': round(np.random.exponential(10), 1),
            'visibility': round(np.random.normal(12, 5), 1),
            'precipitation': round(max(0, np.random.exponential(1)), 1),
            'pressure': round(np.random.normal(1013, 20), 1),
            'weather_condition': np.random.choice([
                'Clear', 'Clouds', 'Rain', 'Drizzle', 'Mist', 'Fog'
            ], p=[0.3, 0.4, 0.1, 0.05, 0.1, 0.05])
        }
    
    def get_historical_data(self, city: str, days: int = 30) -> pd.DataFrame:
        """
        Generate historical weather data for training purposes.
        In real implementation, this would fetch from historical API.
        """
        print(f"Generating {days} days of historical data for {city}...")
        
        data = []
        for i in range(days):
            date = datetime.now() - timedelta(days=i)
            
            # Generate consistent but varied historical data
            np.random.seed(hash(f"{city}_{date.date()}") % (2**32))
            weather = self._generate_synthetic_weather(city)
            weather['timestamp'] = date.isoformat()
            weather['date'] = date.date().isoformat()
            
            data.append(weather)
        
        df = pd.DataFrame(data)
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def batch_collect_cities(self, cities: List[str], days: int = 30) -> pd.DataFrame:
        """
        Collect weather data for multiple cities.
        """
        all_data = []
        
        for city in cities:
            print(f"Collecting data for {city}...")
            city_data = self.get_historical_data(city, days)
            all_data.append(city_data)
            time.sleep(0.1)  # Rate limiting
        
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df
    
    def save_data(self, data: pd.DataFrame, filename: str = None):
        """Save collected data to CSV file."""
        if filename is None:
            filename = f"weather_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        filepath = f"data/{filename}"
        data.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
        return filepath
    
    def get_air_quality_features(self, weather_data: Dict) -> Dict:
        """
        Extract features relevant for AQI prediction from weather data.
        """
        return {
            'temperature': weather_data['temperature'],
            'humidity': weather_data['humidity'],
            'wind_speed': weather_data['wind_speed'],
            'visibility': weather_data['visibility'],
            'precipitation': weather_data['precipitation']
        }

# Example usage and testing
if __name__ == "__main__":
    scraper = WeatherScraper()
    
    # Test single city
    weather = scraper.get_weather_data("London")
    print("Current weather:", json.dumps(weather, indent=2))
    
    # Test historical data
    historical = scraper.get_historical_data("London", days=7)
    print(f"\nHistorical data shape: {historical.shape}")
    print(historical.head())
