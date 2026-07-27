"""
Experiment 08: Mini Project - Industrial Fault Classification Model using Sensor Dataset
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script builds an industrial predictive maintenance system using 1D-CNN + Deep Neural Network
to classify machine component faults from multi-sensor time-series telemetry data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("==================================================================")
print(" EXPERIMENT 08: MINI PROJECT - INDUSTRIAL FAULT CLASSIFIER ")
print("==================================================================")

# 1. Dataset Generation / Loading
data_dir = "assignment_8/data"
os.makedirs(data_dir, exist_ok=True)
csv_path = os.path.join(data_dir, "industrial_sensor_fault_data.csv")

np.random.seed(42)
num_samples = 3000

# Synthesizing Industrial Telemetry Data:
# Features: Vibration_RMS (g), Temperature (°C), Acoustic_Emission (dB), Motor_Current (A), Pressure (bar)
fault_classes = {
    0: "Normal Operation",
    1: "Bearing Degradation",
    2: "Overheating Fault",
    3: "Rotor Imbalance"
}

data = []
for _ in range(num_samples):
    label = np.random.choice([0, 1, 2, 3], p=[0.4, 0.2, 0.2, 0.2])
    
    if label == 0: # Normal
        vib = np.random.normal(0.5, 0.1)
        temp = np.random.normal(45, 3.0)
        acoust = np.random.normal(30, 2.0)
        curr = np.random.normal(10, 0.5)
        press = np.random.normal(5, 0.2)
    elif label == 1: # Bearing Degradation
        vib = np.random.normal(2.5, 0.4) # High vibration
        temp = np.random.normal(55, 4.0)
        acoust = np.random.normal(65, 5.0) # High noise
        curr = np.random.normal(11.5, 0.8)
        press = np.random.normal(5, 0.3)
    elif label == 2: # Overheating
        vib = np.random.normal(0.8, 0.15)
        temp = np.random.normal(85, 6.0) # Critical temperature
        acoust = np.random.normal(40, 3.0)
        curr = np.random.normal(14.0, 1.2) # High current draw
        press = np.random.normal(6.5, 0.4)
    elif label == 3: # Rotor Imbalance
        vib = np.random.normal(3.8, 0.6) # Severe vibration
        temp = np.random.normal(60, 4.0)
        acoust = np.random.normal(50, 4.0)
        curr = np.random.normal(12.0, 0.9)
        press = np.random.normal(5.2, 0.3)
        
    data.append([vib, temp, acoust, curr, press, label])

df = pd.DataFrame(data, columns=['Vibration_RMS', 'Temperature_C', 'Acoustic_dB', 'Motor_Current_A', 'Pressure_bar', 'Fault_Class'])
df.to_csv(csv_path, index=False)
print(f"Industrial Sensor Dataset generated & saved to: {csv_path}")

# 2. Data Preprocessing
X = df.drop(columns=['Fault_Class']).values
y = df['Fault_Class'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Reshape for 1D-CNN: (samples, timesteps/features, channels)
X_train_cnn = np.expand_dims(X_train_scaled, axis=2)
X_test_cnn = np.expand_dims(X_test_scaled, axis=2)

# 3. Build Deep Learning Architecture (1D ConvNet + Dense)
model = keras.Sequential([
    layers.Input(shape=(X_train_cnn.shape[1], 1)),
    layers.Conv1D(32, kernel_size=2, activation='relu', name='Conv1D_1'),
    layers.BatchNormalization(),
    layers.Conv1D(64, kernel_size=2, activation='relu', name='Conv1D_2'),
    layers.Flatten(),
    layers.Dense(64, activation='relu', name='Dense_64'),
    layers.Dropout(0.3),
    layers.Dense(4, activation='softmax', name='Fault_Output')
])

model.summary()

# 4. Compilation & Training
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train_cnn, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.15,
    verbose=1
)

# 5. Model Evaluation
print("\n--- Test Set Evaluation ---")
test_loss, test_acc = model.evaluate(X_test_cnn, y_test, verbose=0)
print(f"Test Loss    : {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")

y_pred_probs = model.predict(X_test_cnn)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=list(fault_classes.values()), digits=4))

# 6. Visualization & Saving
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss & Accuracy Plot
axes[0].plot(history.history['loss'], label='Train Loss', color='blue')
axes[0].plot(history.history['val_loss'], label='Val Loss', color='red', linestyle='--')
axes[0].set_title('Industrial Fault Detector Loss Curve')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].legend()
axes[0].grid(True)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=list(fault_classes.values()), yticklabels=list(fault_classes.values()))
axes[1].set_title('Sensor Fault Diagnosis Confusion Matrix')
axes[1].set_xlabel('Predicted Fault')
axes[1].set_ylabel('True Fault')

plt.tight_layout()
plot_path = "assignment_8/fault_classification_results.png"
plt.savefig(plot_path, dpi=300)
print(f"Results plot saved to: {plot_path}")

# Export Model
model.save("assignment_8/fault_detection_model.h5")
print("Trained model saved to assignment_8/fault_detection_model.h5")
