"""
Dataset downloader/preparer for Assignment 4 (MNIST Dataset).
Saves dataset locally to assignment_4/data/mnist.npz
"""

import os
import numpy as np
from sklearn.datasets import fetch_openml

def prepare_mnist():
    data_dir = "assignment_4/data"
    os.makedirs(data_dir, exist_ok=True)
    npz_path = os.path.join(data_dir, "mnist.npz")
    
    if os.path.exists(npz_path):
        print(f"MNIST dataset already exists at: {npz_path}")
        return

    print("Downloading MNIST 784 via openml/keras...")
    try:
        from tensorflow import keras
        (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    except Exception:
        mnist = fetch_openml('mnist_784', version=1, as_frame=False)
        X, y = mnist.data.reshape(-1, 28, 28).astype(np.uint8), mnist.target.astype(np.uint8)
        X_train, y_train = X[:60000], y[:60000]
        X_test, y_test = X[60000:], y[60000:]
        
    np.savez_compressed(npz_path, x_train=X_train, y_train=y_train, x_test=X_test, y_test=y_test)
    print(f"MNIST dataset saved locally to: {npz_path}")

if __name__ == "__main__":
    prepare_mnist()
