"""
Dataset downloader/preparer for Assignment 3 (Activation Function Benchmark Dataset).
Saves synthetic classification dataset to assignment_3/data/activation_benchmark_data.csv
"""

import os
import pandas as pd
from sklearn.datasets import make_classification

def prepare_data():
    data_dir = "assignment_3/data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "activation_benchmark_data.csv")
    
    X, y = make_classification(n_samples=2000, n_features=40, n_informative=25, 
                               n_classes=2, random_state=42)
    df = pd.DataFrame(X, columns=[f"feature_{i+1}" for i in range(40)])
    df['target'] = y
    df.to_csv(csv_path, index=False)
    print(f"Activation benchmark dataset saved to: {csv_path}")

if __name__ == "__main__":
    prepare_data()
