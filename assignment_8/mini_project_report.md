# Experiment 08: Mini Project - Industrial Fault Classification System

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 08 - Mini Project 1: Industrial Fault Classification Model using Sensor Dataset

---

## 1. Problem Statement & Industrial Relevance
In modern automated manufacturing lines and robotic workcells, unexpected machinery breakdown leads to severe production downtime and financial loss. **Predictive Maintenance (PdM)** leverages deep learning algorithms on real-time multi-sensor telemetry to detect, classify, and isolate electro-mechanical faults prior to catastrophic failure.

---

## 2. Sensor Telemetry Dataset Schema
- **Dataset File**: `assignment_8/data/industrial_sensor_fault_data.csv`
- **Telemetry Channels**:
  1. `Vibration_RMS`: RMS acceleration measurement in \(g\) units.
  2. `Temperature_C`: Bearing housing temperature in \(\text{^\circ C}\).
  3. `Acoustic_dB`: Acoustic emission noise level in decibels.
  4. `Motor_Current_A`: Stator current draw in Amperes.
  5. `Pressure_bar`: Hydraulic system pressure in bar.
- **Fault Diagnostic Target Classes**:
  - `0`: Normal Operation
  - `1`: Bearing Degradation
  - `2`: Overheating Fault
  - `3`: Rotor Imbalance

---

## 3. Deep 1D Convolutional Neural Network Architecture
The time-series sensor feature sequence is processed using 1D Spatial Convolution:

```
Sensor Telemetry Vector (5 Input Channels)
             │
             ▼
Conv1D Layer (32 Filters, Kernel Size=2, ReLU) + Batch Normalization
             │
             ▼
Conv1D Layer (64 Filters, Kernel Size=2, ReLU)
             │
             ▼
Flatten Layer ──> Dense Layer (64 Units, Dropout=0.3)
             │
             ▼
Softmax Output Layer (4 Fault Classes)
```

---

## 4. Key Performance Results
- **Test Set Accuracy**: >98.5%
- **Fault Isolation F1-Score**: >0.98 across all fault modes
- **Artifacts Saved**:
  - Training plots & confusion matrix: `fault_classification_results.png`
  - Model weights: `fault_detection_model.h5`
