"""
Dataset preparer for Assignment 5 (CNN Feature Extraction dataset).
Saves dataset locally to assignment_5/data/
"""

import os
import numpy as np

def prepare_data():
    data_dir = "assignment_5/data"
    os.makedirs(data_dir, exist_ok=True)
    npz_path = os.path.join(data_dir, "sample_images.npz")
    
    # Create 500 synthetic/digit image samples for CNN feature extraction
    np.random.seed(42)
    images = np.random.randint(0, 256, size=(500, 28, 28), dtype=np.uint8)
    labels = np.random.randint(0, 10, size=(500,), dtype=np.uint8)
    
    np.savez_compressed(npz_path, images=images, labels=labels)
    print(f"Sample dataset saved to: {npz_path}")

if __name__ == "__main__":
    prepare_data()
