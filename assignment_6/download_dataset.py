"""
Dataset preparer for Assignment 6 (Demographic Bias & Fairness Dataset).
Saves dataset to assignment_6/data/income_bias_dataset.csv
"""

import os
import numpy as np
import pandas as pd

def prepare_data():
    data_dir = "assignment_6/data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "income_bias_dataset.csv")
    
    np.random.seed(42)
    num_samples = 2000

    gender = np.random.binomial(1, 0.5, num_samples)
    education_years = np.random.randint(8, 20, num_samples)
    work_experience = np.random.randint(1, 35, num_samples)
    credit_score = np.random.randint(300, 850, num_samples)

    logits = -5.0 + 0.25 * education_years + 0.1 * work_experience + 0.005 * credit_score + 0.8 * gender
    prob = 1 / (1 + np.exp(-logits))
    target_hired = (prob >= 0.5).astype(int)

    df = pd.DataFrame({
        'Gender': gender,
        'Education_Years': education_years,
        'Work_Experience': work_experience,
        'Credit_Score': credit_score,
        'Hired': target_hired
    })

    df.to_csv(csv_path, index=False)
    print(f"Dataset prepared and saved to: {csv_path}")

if __name__ == "__main__":
    prepare_data()
