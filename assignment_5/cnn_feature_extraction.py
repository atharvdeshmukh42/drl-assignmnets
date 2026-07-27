"""
Experiment 05: Feature Extraction and Visualization using CNN
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script builds a Convolutional Neural Network (CNN), extracts intermediate 
feature maps across convolutional layers, and visualizes feature space using t-SNE.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

print("==================================================================")
print(" EXPERIMENT 05: CNN FEATURE EXTRACTION AND VISUALIZATION ")
print("==================================================================")

# 1. Prepare Dataset
data_dir = "assignment_5/data"
os.makedirs(data_dir, exist_ok=True)

mnist_path = "assignment_4/data/mnist.npz"
if os.path.exists(mnist_path):
    print(f"Loading dataset from {mnist_path}...")
    with np.load(mnist_path) as f:
        X_train, y_train = f['x_train'], f['y_train']
        X_test, y_test = f['x_test'], f['y_test']
else:
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# Normalize and add channel dimension (28, 28, 1)
X_train_cnn = np.expand_dims(X_train.astype('float32') / 255.0, -1)
X_test_cnn = np.expand_dims(X_test.astype('float32') / 255.0, -1)

# 2. Build CNN Architecture
cnn_model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu', name='Conv_1'),
    layers.MaxPooling2D((2, 2), name='MaxPool_1'),
    layers.Conv2D(64, (3, 3), activation='relu', name='Conv_2'),
    layers.MaxPooling2D((2, 2), name='MaxPool_2'),
    layers.Conv2D(64, (3, 3), activation='relu', name='Conv_3'),
    layers.Flatten(name='Flatten'),
    layers.Dense(64, activation='relu', name='Embedding_Dense'),
    layers.Dense(10, activation='softmax', name='Output')
])

cnn_model.summary()

cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\n--- Training CNN Model (2 Epochs) ---")
cnn_model.fit(X_train_cnn, y_train, epochs=2, batch_size=128, validation_split=0.1, verbose=1)

# 3. Intermediate Feature Map Extraction
sample_img = X_test_cnn[0:1] # Select first test image
sample_label = y_test[0]

# Sub-model to extract outputs of Conv layers
layer_outputs = [layer.output for layer in cnn_model.layers if 'Conv' in layer.name]
activation_model = models.Model(inputs=cnn_model.input, outputs=layer_outputs)

activations = activation_model.predict(sample_img)

# Plot Feature Maps for Conv_1 and Conv_2
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
fig.suptitle(f"CNN Feature Maps for Test Image Digit '{sample_label}'", fontsize=14, fontweight='bold')

# Conv_1 Feature maps (first 8 filters)
for i in range(8):
    axes[0, i].imshow(activations[0][0, :, :, i], cmap='viridis')
    axes[0, i].axis('off')
    axes[0, i].set_title(f"Conv1 F{i+1}")

# Conv_2 Feature maps (first 8 filters)
for i in range(8):
    axes[1, i].imshow(activations[1][0, :, :, i], cmap='viridis')
    axes[1, i].axis('off')
    axes[1, i].set_title(f"Conv2 F{i+1}")

plt.tight_layout()
feat_map_path = "assignment_5/cnn_feature_maps.png"
plt.savefig(feat_map_path, dpi=300)
print(f"Feature map visualization saved to: {feat_map_path}")

# 4. Extract High-Dimensional Dense Embeddings & t-SNE Visualization
print("\n--- Computing t-SNE Feature Embeddings ---")
embedding_model = models.Model(inputs=cnn_model.input, outputs=cnn_model.get_layer('Embedding_Dense').output)

num_tsne_samples = 1000
test_sub_X = X_test_cnn[:num_tsne_samples]
test_sub_y = y_test[:num_tsne_samples]

features_64d = embedding_model.predict(test_sub_X)

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
features_2d = tsne.fit_transform(features_64d)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=test_sub_y, cmap='tab10', alpha=0.8, s=20)
plt.colorbar(scatter, label='Digit Class (0-9)')
plt.title("t-SNE Projection of 64-Dimensional CNN Feature Embeddings", fontsize=14, fontweight='bold')
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.grid(True, linestyle='--', alpha=0.5)

tsne_path = "assignment_5/tsne_feature_embeddings.png"
plt.savefig(tsne_path, dpi=300)
print(f"t-SNE embedding plot saved to: {tsne_path}")
