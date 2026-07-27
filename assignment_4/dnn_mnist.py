"""
Experiment 04: Implementation of Deep Neural Network (DNN) for MNIST Image Classification
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script downloads/loads the MNIST dataset into assignment_4/data/,
trains a Deep Neural Network (DNN), and evaluates classification performance.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("==================================================================")
print(" EXPERIMENT 04: DEEP NEURAL NETWORK (DNN) FOR MNIST CLASSIFICATION ")
print("==================================================================")

# 1. Prepare Data Directory and Load Dataset
data_dir = "assignment_4/data"
os.makedirs(data_dir, exist_ok=True)

mnist_path = os.path.join(data_dir, "mnist.npz")
if not os.path.exists(mnist_path):
    print("Fetching MNIST dataset from Keras repository...")
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data(path="mnist.npz")
    # Save a local copy into assignment_4/data/
    np.savez_compressed(mnist_path, x_train=X_train, y_train=y_train, x_test=X_test, y_test=y_test)
    print(f"Local copy of MNIST saved at: {mnist_path}")
else:
    print(f"Loading local MNIST dataset from {mnist_path}...")
    with np.load(mnist_path) as f:
        X_train, y_train = f['x_train'], f['y_train']
        X_test, y_test = f['x_test'], f['y_test']

print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}, Image shape: {X_train.shape[1:]}")

# 2. Data Normalization & Reshaping
X_train_norm = X_train.astype('float32') / 255.0
X_test_norm = X_test.astype('float32') / 255.0

# 3. Deep Neural Network Architecture
model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28), name='Flatten_Input'),
    layers.Dense(512, activation='relu', name='Dense_512'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(256, activation='relu', name='Dense_256'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(128, activation='relu', name='Dense_128'),
    layers.Dense(10, activation='softmax', name='Softmax_Output')
])

model.summary()

# 4. Compilation & Training
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True
)

history = model.fit(
    X_train_norm, y_train,
    validation_split=0.1,
    epochs=3,
    batch_size=128,
    callbacks=[early_stopping],
    verbose=1
)

# 5. Model Evaluation
print("\n--- Test Set Evaluation ---")
test_loss, test_acc = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"Test Cross-Entropy Loss: {test_loss:.4f}")
print(f"Test Accuracy           : {test_acc * 100:.2f}%")

y_pred_probs = model.predict(X_test_norm)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

# 6. Plot Loss & Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'], label='Train Loss', color='blue', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Val Loss', color='red', linestyle='--', linewidth=2)
axes[0].set_title('DNN MNIST Loss Curve')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], cbar=False)
axes[1].set_title('Confusion Matrix (MNIST 10 Classes)')
axes[1].set_xlabel('Predicted Digit')
axes[1].set_ylabel('True Digit')

plt.tight_layout()
plt.savefig("assignment_4/mnist_dnn_results.png", dpi=300)
print("Training results plot saved to assignment_4/mnist_dnn_results.png")

# 7. Sample Prediction Grid Visualization
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.ravel()
for i in range(10):
    axes[i].imshow(X_test[i], cmap='gray')
    axes[i].set_title(f"True: {y_test[i]} | Pred: {y_pred[i]}", color=('green' if y_test[i]==y_pred[i] else 'red'))
    axes[i].axis('off')

plt.tight_layout()
plt.savefig("assignment_4/mnist_predictions.png", dpi=300)
print("Prediction grid saved to assignment_4/mnist_predictions.png")

# Save Trained Model
model.save("assignment_4/mnist_dnn_model.h5")
print("Saved trained model to assignment_4/mnist_dnn_model.h5")
