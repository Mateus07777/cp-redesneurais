import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib, os, math

os.makedirs('../results', exist_ok=True)
data = fetch_california_housing(as_frame=True)
X, y = data.data.values, data.target.values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
def build_model(input_shape):
    model = keras.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
model = build_model(X_train.shape[1])
model.fit(X_train, y_train, validation_split=0.1, epochs=50, batch_size=32, verbose=0)
mse, mae = model.evaluate(X_test, y_test, verbose=0)
y_pred = model.predict(X_test).flatten()
rmse = math.sqrt(mean_squared_error(y_test, y_pred))
with open('../results/housing_metrics.txt', 'w') as f:
    f.write(f"MSE={mse:.4f}\nMAE={mae:.4f}\nRMSE={rmse:.4f}\n")
print("Finished. Metrics saved to ../results/housing_metrics.txt")
