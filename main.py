import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import requests
from datetime import datetime, timedelta

# Synthetic Data Generation
def generate_synthetic_data(num_samples=100):
    data = {
        'timestamp': [datetime.now() + timedelta(hours=i) for i in range(num_samples)],
        'sensor_aqi': np.random.randint(20, 150, num_samples),
        'temperature': np.random.uniform(10, 30, num_samples),
        'humidity': np.random.uniform(30, 90, num_samples),
        'traffic_volume': np.random.randint(50, 500, num_samples)
    }
    return pd.DataFrame(data)

# Weather API Simulation (replace with actual API call)
def get_weather_data(timestamp):
    # In a real application, this would call a weather API
    # For simulation, return a fixed temperature and humidity
    return 25.0, 60.0

# Data Preprocessing
def preprocess_data(df):
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df = df.drop('timestamp', axis=1)
    return df

# Feature Scaling
def scale_data(df, features_to_scale):
    scaler = MinMaxScaler()
    df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
    return df, scaler

# Create LSTM Model
def create_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

# Main Function
def main():
    # 1. Data Acquisition (Synthetic)
    df = generate_synthetic_data()

    # 2. Weather Data Integration (Simulated)
    weather_temps = []
    weather_humidities = []
    for i in range(len(df)):
        temp, humidity = get_weather_data(df['timestamp'].iloc[i])
        weather_temps.append(temp)
        weather_humidities.append(humidity)

    # Add weather data to the DataFrame (using synthetic weather data)
    df['temperature'] = weather_temps
    df['humidity'] = weather_humidities

    # 3. Data Preprocessing
    df = preprocess_data(df.copy()) # prevent SettingWithCopyWarning

    # 4. Feature Scaling
    features_to_scale = ['sensor_aqi', 'temperature', 'humidity', 'traffic_volume', 'hour', 'day_of_week']
    df, scaler = scale_data(df.copy(), features_to_scale) # prevent SettingWithCopyWarning

    # 5. Prepare Data for LSTM
    X = df.drop('sensor_aqi', axis=1).values
    y = df['sensor_aqi'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    # 6. Model Training
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = create_lstm_model(input_shape)
    model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

    # 7. Model Evaluation (Simplified)
    loss = model.evaluate(X_test, y_test, verbose=0)
    print(f'Mean Squared Error on Test Data: {loss}')

    # 8. Prediction (Simplified - single point forecast)
    last_known_values = X_test[-1].reshape((1, X_test.shape[1], X_test.shape[2]))
    predicted_aqi_scaled = model.predict(last_known_values)
    predicted_aqi = scaler.inverse_transform(np.concatenate((predicted_aqi_scaled, np.zeros((1, len(features_to_scale) - 1))), axis=1))[:, 0]

    print(f'Predicted AQI: {predicted_aqi}')

if __name__ == "__main__":
    main()