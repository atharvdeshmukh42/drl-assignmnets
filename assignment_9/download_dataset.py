"""
Dataset preparer for Assignment 9 (Robotic Joint Degradation & RUL Dataset).
Saves dataset to assignment_9/data/robotic_joint_degradation.csv
"""

import os
import numpy as np
import pandas as pd

def prepare_data():
    data_dir = "assignment_9/data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "robotic_joint_degradation.csv")
    
    np.random.seed(42)
    cycles = np.arange(1, 101)
    baseline_degradation = 1.0 - 0.002 * cycles - 0.00008 * (cycles ** 2)
    sensor_noise = np.random.normal(0, 0.02, size=len(cycles))
    health_indicator = np.clip(baseline_degradation + sensor_noise, 0, 1.0)

    df = pd.DataFrame({
        'Cycle': cycles,
        'Health_Indicator': health_indicator
    })

    df.to_csv(csv_path, index=False)
    print(f"Robotic degradation dataset saved to: {csv_path}")

if __name__ == "__main__":
    prepare_data()
