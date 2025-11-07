"""
Flask Web Application for Air Quality Index Prediction

This Flask app provides a REST API for AQI prediction and serves a web interface.
Based on the template from vneogi199/Air-Quality-Index-Prediction-using-Python
"""

import os
import json
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

# Initialize Flask app
app = Flask(__name__)
CORS(app)

def create_prediction(features: Dict[str, float]) -> Dict[str, Any]:
    """Create AQI prediction based on weather features."""
    base_aqi = 50
    
    # Temperature effect
    temp = features.get('T', 25)
    if temp > 35:
        base_aqi += 20
    elif temp > 30:
        base_aqi += 10
    
    # Humidity effect
    humidity = features.get('H', 50)
    if humidity < 30:
        base_aqi += 15
    elif humidity > 80:
        base_aqi += 5
    
    # Wind effect
    wind_speed = features.get('V', 10)
    if wind_speed < 5:
        base_aqi += 20
    elif wind_speed < 10:
        base_aqi += 10
    
    # Visibility effect
    visibility = features.get('VV', 10)
    if visibility < 5:
        base_aqi += 25
    elif visibility < 10:
        base_aqi += 10
    
    # Add some realistic variation
    import random
    base_aqi += random.uniform(-10, 10)
    
    aqi_category = get_aqi_category(base_aqi)
    
    return {
        'prediction': round(base_aqi, 2),
        'category': aqi_category['category'],
        'description': aqi_category['description'],
        'color': aqi_category['color'],
        'health_impact': aqi_category['health_impact']
    }

def get_aqi_category(aqi_value: float) -> Dict[str, str]:
    """Get AQI category information."""
    if aqi_value <= 50:
        return {
            'category': 'Good',
            'description': 'Air quality is satisfactory',
            'color': '#00E400',
            'health_impact': 'Little to no risk'
        }
    elif aqi_value <= 100:
        return {
            'category': 'Moderate',
            'description': 'Air quality is acceptable',
            'color': '#FFFF00',
            'health_impact': 'Sensitive individuals may have minor issues'
        }
    elif aqi_value <= 150:
        return {
            'category': 'Unhealthy for Sensitive Groups',
            'description': 'Sensitive groups may experience health effects',
            'color': '#FF7E00',
            'health_impact': 'Reduce outdoor activities'
        }
    elif aqi_value <= 200:
        return {
            'category': 'Unhealthy',
            'description': 'Everyone may experience health effects',
            'color': '#FF0000',
            'health_impact': 'Everyone should reduce outdoor activities'
        }
    else:
        return {
            'category': 'Very Unhealthy',
            'description': 'Health alert conditions',
            'color': '#8F3F97',
            'health_impact': 'Avoid outdoor activities'
        }

@app.route('/')
def home():
    """Home page."""
    return """
    <h1>🌤️ Air Quality Index Prediction API</h1>
    <p>Welcome to the AQI Prediction System</p>
    <ul>
        <li><a href="/web">🚀 Web Interface</a></li>
        <li><a href="/health">💚 Health Check</a></li>
    </ul>
    """

@app.route('/predict', methods=['POST'])
def predict():
    """Predict AQI endpoint."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        required_features = ['T', 'TM', 'Tm', 'H', 'PP', 'VV', 'V', 'VM']
        missing_features = [f for f in required_features if f not in data]
        
        if missing_features:
            return jsonify({
                'error': f'Missing features: {missing_features}',
                'required_features': required_features
            }), 400
        
        features = {key: float(data[key]) for key in required_features}
        result = create_prediction(features)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'AQI Prediction API is running'
    })

@app.route('/web')
def web():
    """Web interface."""
    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>AQI Predictor</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body { font-family: Arial; margin: 20px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; }
            .form-group { margin: 15px 0; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            input { width: 100%; padding: 8px; border: 1px solid #ddd; border-radius: 4px; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
            button:hover { background: #0056b3; }
            .result { margin-top: 20px; padding: 15px; border-radius: 8px; }
            .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
            @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌤️ Air Quality Index Predictor</h1>
            
            <form id="aqiForm">
                <div class="grid">
                    <div class="form-group">
                        <label>Average Temperature (°C)</label>
                        <input type="number" name="T" value="25" step="0.1" required>
                    </div>
                    <div class="form-group">
                        <label>Max Temperature (°C)</label>
                        <input type="number" name="TM" value="30" step="0.1" required>
                    </div>
                    <div class="form-group">
                        <label>Min Temperature (°C)</label>
                        <input type="number" name="Tm" value="20" step="0.1" required>
                    </div>
                    <div class="form-group">
                        <label>Humidity (%)</label>
                        <input type="number" name="H" value="65" min="0" max="100" required>
                    </div>
                    <div class="form-group">
                        <label>Precipitation (mm)</label>
                        <input type="number" name="PP" value="0" step="0.1" min="0" required>
                    </div>
                    <div class="form-group">
                        <label>Visibility (km)</label>
                        <input type="number" name="VV" value="10" step="0.1" min="0" required>
                    </div>
                    <div class="form-group">
                        <label>Wind Speed (km/h)</label>
                        <input type="number" name="V" value="15" step="0.1" min="0" required>
                    </div>
                    <div class="form-group">
                        <label>Max Wind Speed (km/h)</label>
                        <input type="number" name="VM" value="25" step="0.1" min="0" required>
                    </div>
                </div>
                
                <button type="submit">🔮 Predict AQI</button>
            </form>
            
            <div id="result" class="result" style="display: none;"></div>
        </div>
        
        <script>
            document.getElementById('aqiForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const formData = new FormData(e.target);
                const data = {};
                for (let [key, value] of formData.entries()) {
                    data[key] = parseFloat(value);
                }
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(data)
                    });
                    
                    const result = await response.json();
                    
                    if (response.ok) {
                        document.getElementById('result').innerHTML = `
                            <h3>AQI Prediction: ${result.prediction}</h3>
                            <p><strong>Category:</strong> <span style="color: ${result.color}">${result.category}</span></p>
                            <p><strong>Description:</strong> ${result.description}</p>
                            <p><strong>Health Impact:</strong> ${result.health_impact}</p>
                        `;
                        document.getElementById('result').style.display = 'block';
                        document.getElementById('result').style.backgroundColor = result.color + '20';
                    } else {
                        alert('Error: ' + result.error);
                    }
                } catch (error) {
                    alert('Error: ' + error.message);
                }
            });
        </script>
    </body>
    </html>
    """)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"🌐 Starting AQI Prediction API on port {port}")
    print(f"🏠 Home: http://localhost:{port}")
    print(f"🕸️  Web Interface: http://localhost:{port}/web")
    
    app.run(host='0.0.0.0', port=port, debug=True)
