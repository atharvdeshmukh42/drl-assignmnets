# Experiment 09: Contemporary Topics Seminar Paper

**Title**: Predictive Maintenance using Deep Learning and Edge AI for Industrial Robotics  
**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 09 - Contemporary Topics Seminar / Case Study

---

## Abstract
Industry 4.0 demands ultra-reliable robotic automation with zero unplanned downtime. Traditional reactive and preventive maintenance strategies are being superseded by **Predictive Maintenance (PdM)** driven by Deep Learning (DL) and **Edge AI**. This paper reviews modern neural network architectures (1D CNNs, BiLSTM, Autoencoders, Transformers) deployed on edge compute hardware (NVIDIA Jetson, ARM Cortex microcontrollers) for real-time fault diagnosis and Remaining Useful Life (RUL) estimation in robotic manipulators.

---

## 1. Introduction & Background
As manufacturing plants transition to fully autonomous smart factories, industrial robots perform high-speed assembly, welding, and material handling. Wear and tear in mechanical components (gearboxes, harmonic drives, bearings) degrades precision and eventually leads to line failure. Edge AI enables on-device neural inferencing directly at the sensor node, bypassing network latency and cloud bandwidth constraints.

---

## 2. Deep Learning Architectures for Predictive Maintenance

1. **Autoencoders for Unsupervised Anomaly Detection**:
   - Trained exclusively on healthy baseline telemetry.
   - High reconstruction error \(\|x - \hat{x}\|^2\) flags emerging structural anomalies.

2. **1D Convolutional Neural Networks (1D-CNNs)**:
   - Extract spatio-temporal features directly from high-frequency vibration signals without manual Fourier transform (FFT) feature engineering.

3. **Recurrent & Attention Architectures (LSTM / Transformers)**:
   - Model long-term temporal dependencies to forecast Remaining Useful Life (RUL) degradation curves.

---

## 3. Edge AI Deployment Pipeline
To execute deep learning models directly on embedded robotic controllers:
- **Model Quantization**: Converting 32-bit floating-point weights to INT8 precision via TensorRT or ONNX Runtime.
- **Pruning & Distillation**: Removing non-critical neural weights to meet sub-millisecond real-time execution constraints.

---

## 4. Simulation Artifacts
- Degradation & RUL trajectory script: `predictive_maintenance_demo.py`
- Plot visualization: `rul_degradation_plot.png`
