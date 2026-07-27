"""
Dataset preparer for Assignment 8 (Industrial Sensor Fault Telemetry Dataset).
Saves dataset to assignment_8/data/industrial_sensor_fault_data.csv
"""

import os
import numpy as np
import pandas as pd

def prepare_data():
    data_dir = "assignment_8/data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "industrial_sensor_fault_data.csv")
    
    np.random.seed(42)
    num_samples = 3000

    data = []
    for _ in range(num_samples):
        label = np.random.choice([0, 1, 2, 3], p=[0.4, 0.2, 0.2, 0.2])
        if label == 0:
            vib, temp, acoust, curr, press = np.random.normal(0.5, 0.1), np.random.normal(45, 3.0), np.random.normal(30, 2.0), np.random.normal(10, 0.5), np.random.normal(5, 0.2)
        elif label == 1:
            vib, temp, acoust, curr, press = np.random.normal(2.5, 0.4), np.random.normal(55, 4.0), np.random.normal(65, 5.0), np.random.normal(11.5, 0.8), np.random.normal(5, 0.3)
        elif label == 2:
            vib, temp, acoust, curr, press = np.random.normal(0.8, 0.15), np.random.normal(85, 6.0), np.random.normal(40, 3.0), np.random.normal(14.0, 1.2), np.random.normal(6.5, 0.4)
        elif label == 3:
            vib, temp, acoust, curr, press = np.random.normal(3.8, 0.6), np.random.normal(60, 4.0), np.random.normal(50, 4.0), np.random.normal(12.0, 0.9), np.random.normal(5.2, 0.3)
            
        data.append([vib, temp, acoust, curr, press, label])

    df = pd.DataFrame(data, columns=['Vibration_RMS', 'Temperature_C', 'Acoustic_dB', 'Motor_Current_A', 'Pressure_bar', 'Fault_Class'])
    df.to_csv(csv_path, index=False)
    print(f"Industrial Sensor Dataset generated & saved to: {csv_path}")

if __name__ == "__main__":
    prepare_data()
