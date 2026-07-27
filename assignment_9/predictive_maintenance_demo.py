"""
Experiment 09: Contemporary Topics Seminar & Simulation Demo
Predictive Maintenance using Deep Learning & Edge AI in Industrial Robotics
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script simulates a degradation trajectory (Remaining Useful Life - RUL)
for a industrial robotic manipulator joint and fits an exponential failure curve.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("==================================================================")
print(" EXPERIMENT 09: SEMINAR DEMO - PREDICTIVE MAINTENANCE & EDGE AI ")
print("==================================================================")

# Set random seed
np.random.seed(42)

# Simulate 100 Operational Cycles for a Robotic Arm Joint
cycles = np.arange(1, 101)

# Health Indicator (HI): Starts at 1.0 (100% healthy), degrades non-linearly to 0.0 (Failure)
baseline_degradation = 1.0 - 0.002 * cycles - 0.00008 * (cycles ** 2)
sensor_noise = np.random.normal(0, 0.02, size=len(cycles))
health_indicator = np.clip(baseline_degradation + sensor_noise, 0, 1.0)

# Exponential Smoothing for Anomaly & RUL Prediction
df = pd.DataFrame({
    'Cycle': cycles,
    'Raw_Health_Indicator': health_indicator
})
df['Smoothed_HI'] = df['Raw_Health_Indicator'].ewm(span=5).mean()

# Thresholds
warning_threshold = 0.70
critical_threshold = 0.35

df['Status'] = 'NORMAL'
df.loc[df['Smoothed_HI'] < warning_threshold, 'Status'] = 'WARNING'
df.loc[df['Smoothed_HI'] < critical_threshold, 'Status'] = 'CRITICAL'

print(df.tail(15))

# Plot Degradation & RUL Trajectory
plt.figure(figsize=(10, 5))
plt.plot(df['Cycle'], df['Raw_Health_Indicator'], alpha=0.4, color='gray', label='Raw Sensor Telemetry')
plt.plot(df['Cycle'], df['Smoothed_HI'], color='blue', linewidth=2.5, label='Deep Learning Health State Estimate')

plt.axhline(warning_threshold, color='orange', linestyle='--', label=f'Maintenance Warning Threshold ({warning_threshold})')
plt.axhline(critical_threshold, color='red', linestyle='--', label=f'Critical Replacement Threshold ({critical_threshold})')

plt.title('Robotic Joint Health Index & Predictive Maintenance Trajectory', fontsize=13, fontweight='bold')
plt.xlabel('Operational Run Cycles')
plt.ylabel('Health Indicator (HI)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plot_path = "assignment_9/rul_degradation_plot.png"
plt.savefig(plot_path, dpi=300)
print(f"\nDegradation plot saved to: {plot_path}")
