import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import os

os.makedirs('../results', exist_ok=True)
data = load_wine()
X = data.data
y = data.target.reshape(-1, 1)
ohe = OneHotEncoder(sparse_output=False)
y_ohe = ohe.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y_ohe, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
def build_model(input_shape):
    model = keras.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(3, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model
model = build_model(X_train.shape[1])
history = model.fit(X_train, y_train, validation_split=0.1, epochs=100, batch_size=16, verbose=0)
keras_eval = model.evaluate(X_test, y_test, verbose=0)
y_pred_keras = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)
keras_acc = accuracy_score(y_true, y_pred_keras)
joblib.dump(scaler, '../results/wine_scaler.joblib')
model.save('../results/wine_keras_model')
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, np.argmax(y_train, axis=1))
y_pred_rf = rf.predict(X_test)
rf_acc = accuracy_score(np.argmax(y_test, axis=1), y_pred_rf)
with open('../results/wine_metrics.txt', 'w') as f:
    f.write(f"Keras acc: {keras_acc:.4f}\nRF acc: {rf_acc:.4f}\n")
print("Finished. Metrics saved to ../results/wine_metrics.txt")
