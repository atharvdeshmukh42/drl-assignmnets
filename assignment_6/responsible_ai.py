"""
Experiment 06: Ethics and Responsible AI Module
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script evaluates Demographic Bias, Fairness Metrics (Disparate Impact, Statistical Parity),
and Explainable AI (XAI feature interpretability) for an AI classification model.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

print("==================================================================")
print(" EXPERIMENT 06: RESPONSIBLE AI, FAIRNESS & EXPLAINABILITY (XAI) ")
print("==================================================================")

# 1. Dataset Generation / Loading (Synthetic Census/Credit Dataset with Protected Attribute)
data_dir = "assignment_6/data"
os.makedirs(data_dir, exist_ok=True)
csv_path = os.path.join(data_dir, "income_bias_dataset.csv")

np.random.seed(42)
num_samples = 2000

# Protected Attribute: Gender (0: Female / Unprivileged, 1: Male / Privileged)
gender = np.random.binomial(1, 0.5, num_samples)
education_years = np.random.randint(8, 20, num_samples)
work_experience = np.random.randint(1, 35, num_samples)
credit_score = np.random.randint(300, 850, num_samples)

# Synthetic Bias Injection (Simulating historical systemic bias in dataset)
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

# 2. Train Model
X = df.drop(columns=['Hired'])
y = df['Hired']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Model Overall Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

# 3. Fairness & Bias Evaluation
test_df = X_test.copy()
test_df['True_Label'] = y_test
test_df['Pred_Label'] = y_pred

# Unprivileged Group (Gender = 0) vs Privileged Group (Gender = 1)
group_0 = test_df[test_df['Gender'] == 0] # Female
group_1 = test_df[test_df['Gender'] == 1] # Male

selection_rate_0 = group_0['Pred_Label'].mean() # P(Y_pred=1 | Gender=0)
selection_rate_1 = group_1['Pred_Label'].mean() # P(Y_pred=1 | Gender=1)

statistical_parity_diff = selection_rate_0 - selection_rate_1
disparate_impact_ratio = selection_rate_0 / (selection_rate_1 + 1e-7)

# Equal Opportunity Difference (True Positive Rate Difference)
tpr_0 = ((group_0['Pred_Label'] == 1) & (group_0['True_Label'] == 1)).sum() / max(1, (group_0['True_Label'] == 1).sum())
tpr_1 = ((group_1['Pred_Label'] == 1) & (group_1['True_Label'] == 1)).sum() / max(1, (group_1['True_Label'] == 1).sum())
equal_opportunity_diff = tpr_0 - tpr_1

print("\n------------------- FAIRNESS METRICS REPORT -------------------")
print(f"Selection Rate (Female / Unprivileged) : {selection_rate_0*100:.2f}%")
print(f"Selection Rate (Male / Privileged)   : {selection_rate_1*100:.2f}%")
print(f"Statistical Parity Difference (SPD)  : {statistical_parity_diff:.4f} (Ideal: 0.0)")
print(f"Disparate Impact Ratio (DIR)         : {disparate_impact_ratio:.4f} (Ideal: >= 0.80 Rule)")
print(f"Equal Opportunity Difference (EOD)   : {equal_opportunity_diff:.4f} (Ideal: 0.0)")
print("----------------------------------------------------------------\n")

# Plot Fairness Metrics
plt.figure(figsize=(8, 5))
metrics_names = ['Statistical Parity Diff', 'Disparate Impact Ratio', 'Equal Opportunity Diff']
metrics_values = [statistical_parity_diff, disparate_impact_ratio, equal_opportunity_diff]
colors = ['#FF5722' if v < 0 or v < 0.8 else '#4CAF50' for v in metrics_values]

bars = plt.bar(metrics_names, metrics_values, color=colors, width=0.5)
plt.axhline(0.0, color='black', linestyle='--', alpha=0.7)
plt.axhline(0.8, color='blue', linestyle=':', label='Disparate Impact Threshold (0.8)')
plt.title("Fairness & Demographic Bias Metrics Evaluation", fontsize=13, fontweight='bold')
plt.ylabel("Metric Value")
plt.legend()
plt.tight_layout()

fairness_plot_path = "assignment_6/fairness_metrics.png"
plt.savefig(fairness_plot_path, dpi=300)
print(f"Fairness evaluation plot saved to: {fairness_plot_path}")

# 4. Explainable AI (XAI) Feature Importance
feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(8, 4))
feature_importances.plot(kind='barh', color='#2196F3')
plt.title("Explainable AI (XAI): Model Feature Importance", fontsize=13, fontweight='bold')
plt.xlabel("Gini Importance Score")
plt.tight_layout()

xai_plot_path = "assignment_6/xai_feature_importance.png"
plt.savefig(xai_plot_path, dpi=300)
print(f"XAI feature importance plot saved to: {xai_plot_path}")
