"""
Dataset downloader/preparer for Assignment 1 (Framework Comparison Benchmark Data).
Saves benchmark dataset to assignment_1/data/framework_benchmark_data.csv
"""

import os
import numpy as np
import pandas as pd

def prepare_data():
    data_dir = "assignment_1/data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "framework_benchmark_data.csv")
    
    np.random.seed(42)
    X = np.random.randn(1000, 50)
    y = np.random.randint(0, 5, size=(1000,))
    
    df = pd.DataFrame(X, columns=[f"dim_{i+1}" for i in range(50)])
    df['class_label'] = y
    df.to_csv(csv_path, index=False)
    print(f"Framework benchmark dataset saved to: {csv_path}")

if __name__ == "__main__":
    prepare_data()
