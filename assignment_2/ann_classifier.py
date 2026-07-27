"""
Experiment 02: Implementation of a simple Artificial Neural Network (ANN) for Classification
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script implements an ANN for binary classification on the Breast Cancer Dataset using TensorFlow / Keras.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("==================================================================")
print(" EXPERIMENT 02: ARTIFICIAL NEURAL NETWORK (ANN) CLASSIFIER ")
print("==================================================================")

# 1. Dataset Setup
csv_path = "assignment_2/data/breast_cancer.csv"
if not os.path.exists(csv_path):
    print("Dataset not found locally. Preparing Breast Cancer dataset...")
    os.makedirs("assignment_2/data", exist_ok=True)
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df.to_csv(csv_path, index=False)
else:
    df = pd.read_csv(csv_path)

print(f"Dataset Loaded Successfully! Samples: {df.shape[0]}, Features: {df.shape[1]-1}")

X = df.drop(columns=['target']).values
y = df['target'].values

# 2. Data Preprocessing & Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. ANN Model Architecture
model = keras.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),
    layers.Dense(32, activation='relu', name='Input_Layer'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu', name='Hidden_Layer_1'),
    layers.Dense(8, activation='relu', name='Hidden_Layer_2'),
    layers.Dense(1, activation='sigmoid', name='Output_Layer')
])

model.summary()

# 4. Compilation & Training
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

history = model.fit(
    X_train_scaled, y_train,
    epochs=3,
    batch_size=32,
    validation_split=0.15,
    verbose=1
)

# 5. Model Evaluation
print("\n--- Model Evaluation on Test Set ---")
test_loss, test_acc, test_auc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss    : {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")
print(f"Test AUC     : {test_auc:.4f}\n")

y_pred_prob = model.predict(X_test_scaled).ravel()
y_pred = (y_pred_prob >= 0.5).astype(int)

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

# 6. Visualization & Plotting
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Loss Plot
axes[0].plot(history.history['loss'], label='Train Loss', color='blue', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Val Loss', color='red', linestyle='--', linewidth=2)
axes[0].set_title('ANN Training & Validation Loss')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Binary Crossentropy Loss')
axes[0].legend()
axes[0].grid(True)

# Accuracy Plot
axes[1].plot(history.history['accuracy'], label='Train Accuracy', color='blue', linewidth=2)
axes[1].plot(history.history['val_accuracy'], label='Val Accuracy', color='red', linestyle='--', linewidth=2)
axes[1].set_title('ANN Training & Validation Accuracy')
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True)

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[2],
            xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
axes[2].set_title('Confusion Matrix Heatmap')
axes[2].set_xlabel('Predicted Label')
axes[2].set_ylabel('True Label')

plt.tight_layout()
results_plot_path = "assignment_2/ann_results.png"
plt.savefig(results_plot_path, dpi=300)
print(f"Evaluation plots saved to: {results_plot_path}")

# Save Model Weights
model.save("assignment_2/ann_model.h5")
print("Trained ANN model saved to: assignment_2/ann_model.h5")
