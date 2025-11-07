#!/usr/bin/env python3
"""
Air Quality Index (AQI) Prediction Tool
Command-line interface for predicting air quality using environmental factors.
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_preprocessing import AQIPreprocessing
from model_trainer import AQIModelTrainer
from web_scraper import WeatherScraper

def get_aqi_category(aqi_value):
    """Convert numeric AQI to descriptive category."""
    if aqi_value <= 50:
        return "Good", "🟢"
    elif aqi_value <= 100:
        return "Moderate", "🟡"
    elif aqi_value <= 150:
        return "Unhealthy for Sensitive Groups", "🟠"
    elif aqi_value <= 200:
        return "Unhealthy", "🔴"
    elif aqi_value <= 300:
        return "Very Unhealthy", "🟣"
    else:
        return "Hazardous", "🟤"

def train_model():
    """Train the AQI prediction model with sample data."""
    print("🔄 Training AQI prediction model...")
    
    # Initialize components
    scraper = WeatherScraper()
    trainer = AQIModelTrainer()
    
    # Generate training data for multiple cities
    cities = ['London', 'Delhi', 'Beijing', 'Los Angeles', 'Mumbai']
    print(f"📊 Collecting training data for {len(cities)} cities...")
    
    training_data = scraper.batch_collect_cities(cities, days=100)
    print(f"✅ Collected {len(training_data)} data points")
    
    # Prepare features and train models
    X, y = trainer.prepare_features(training_data)
    results = trainer.train_models(X, y)
    
    print(f"\n🎯 Best model: {trainer.best_model}")
    best_r2 = results[trainer.best_model]['r2']
    print(f"📈 R² Score: {best_r2:.3f}")
    
    return trainer

def predict_from_weather(city="London", show_details=False):
    """Predict AQI for a city using current weather."""
    print(f"🌤️  Fetching weather data for {city}...")
    
    # Get current weather
    scraper = WeatherScraper()
    weather_data = scraper.get_weather_data(city)
    
    if show_details:
        print(f"\n📊 Current Weather in {city}:")
        print(f"   Temperature: {weather_data['temperature']}°C")
        print(f"   Humidity: {weather_data['humidity']}%")
        print(f"   Wind Speed: {weather_data['wind_speed']} km/h")
        print(f"   Visibility: {weather_data['visibility']} km")
        print(f"   Precipitation: {weather_data['precipitation']} mm")
    
    # Train model and make prediction
    trainer = train_model()
    features = scraper.get_air_quality_features(weather_data)
    predicted_aqi = trainer.predict(features)
    
    # Display results
    category, emoji = get_aqi_category(predicted_aqi)
    
    print(f"\n🎯 AQI Prediction for {city}:")
    print(f"   Air Quality Index: {predicted_aqi:.1f}")
    print(f"   Category: {category} {emoji}")
    
    return predicted_aqi, category

def predict_from_values(temp, humidity, wind_speed, visibility, precipitation, show_details=False):
    """Predict AQI from specific environmental values."""
    print("🔢 Making AQI prediction from provided values...")
    
    if show_details:
        print(f"\n📊 Input Parameters:")
        print(f"   Temperature: {temp}°C")
        print(f"   Humidity: {humidity}%")
        print(f"   Wind Speed: {wind_speed} km/h")
        print(f"   Visibility: {visibility} km")
        print(f"   Precipitation: {precipitation} mm")
    
    # Train model
    trainer = train_model()
    
    # Make prediction
    features = {
        'temperature': temp,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'visibility': visibility,
        'precipitation': precipitation
    }
    
    predicted_aqi = trainer.predict(features)
    category, emoji = get_aqi_category(predicted_aqi)
    
    print(f"\n🎯 AQI Prediction:")
    print(f"   Air Quality Index: {predicted_aqi:.1f}")
    print(f"   Category: {category} {emoji}")
    
    return predicted_aqi, category

def main():
    parser = argparse.ArgumentParser(
        description="🌍 Air Quality Index (AQI) Prediction Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py --city "London"
  python predict.py --city "Delhi" --details
  python predict.py --manual --temp 25 --humidity 60 --wind 15 --visibility 10 --precip 0
  python predict.py --train-only
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--city', type=str, help='Predict AQI for a city using current weather')
    mode_group.add_argument('--manual', action='store_true', help='Predict AQI using manual input values')
    mode_group.add_argument('--train-only', action='store_true', help='Train model only (no prediction)')
    
    # Manual input parameters
    parser.add_argument('--temp', type=float, help='Temperature in Celsius')
    parser.add_argument('--humidity', type=float, help='Humidity percentage (0-100)')
    parser.add_argument('--wind', type=float, help='Wind speed in km/h')
    parser.add_argument('--visibility', type=float, help='Visibility in kilometers')
    parser.add_argument('--precip', type=float, help='Precipitation in mm')
    
    # Options
    parser.add_argument('--details', action='store_true', help='Show detailed information')
    parser.add_argument('--json', action='store_true', help='Output results in JSON format')
    
    args = parser.parse_args()
    
    try:
        if args.train_only:
            trainer = train_model()
            print("✅ Model training completed successfully!")
        
        elif args.manual:
            # Validate manual input
            required_params = ['temp', 'humidity', 'wind', 'visibility', 'precip']
            missing_params = [p for p in required_params if getattr(args, p) is None]
            
            if missing_params:
                print(f"❌ Missing required parameters for manual mode: {missing_params}")
                print("Use --help for usage information")
                sys.exit(1)
            
            aqi, category = predict_from_values(
                args.temp, args.humidity, args.wind, 
                args.visibility, args.precip, args.details
            )
            
            if args.json:
                result = {
                    "aqi": round(aqi, 1),
                    "category": category,
                    "input": {
                        "temperature": args.temp,
                        "humidity": args.humidity,
                        "wind_speed": args.wind,
                        "visibility": args.visibility,
                        "precipitation": args.precip
                    }
                }
                print(json.dumps(result, indent=2))
        
        elif args.city:
            aqi, category = predict_from_weather(args.city, args.details)
            
            if args.json:
                result = {
                    "aqi": round(aqi, 1),
                    "category": category,
                    "city": args.city
                }
                print(json.dumps(result, indent=2))
        
        else:
            # Default: predict for London
            print("🌍 Welcome to AQI Prediction Tool!")
            print("No specific mode selected. Running default prediction for London...")
            aqi, category = predict_from_weather("London", True)
    
    except KeyboardInterrupt:
        print("\n❌ Operation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
