"""
Script to prepare and download the Breast Cancer Wisconsin Diagnostic dataset for Assignment 2.
Saved directly into assignment_2/data/breast_cancer.csv
"""

import os
import pandas as pd
from sklearn.datasets import load_breast_cancer

def download_dataset():
    data_dir = "assignment_2/data"
    os.makedirs(data_dir, exist_ok=True)
    
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    
    csv_path = os.path.join(data_dir, "breast_cancer.csv")
    df.to_csv(csv_path, index=False)
    print(f"Dataset successfully saved to: {csv_path}")
    print(f"Shape of dataset: {df.shape}")

if __name__ == "__main__":
    download_dataset()
