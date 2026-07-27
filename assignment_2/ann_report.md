# Experiment 02: Implementation of Artificial Neural Network (ANN) for Classification

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 02 - Implementation of a simple ANN for classification using TensorFlow / Keras

---

## 1. Objective
To design, implement, and evaluate a multi-layer Artificial Neural Network (ANN) architecture for binary classification on real-world medical data (Breast Cancer Diagnostic Dataset) using TensorFlow and Keras.

---

## 2. Dataset Overview
- **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Samples**: 569 instances
- **Features**: 30 continuous real-valued feature measurements (radius, texture, perimeter, area, smoothness, etc.)
- **Target**: Binary Classification (`0`: Malignant, `1`: Benign)
- **Local Location**: `assignment_2/data/breast_cancer.csv`

---

## 3. ANN Architecture Design
The network architecture was constructed using Keras Sequential API with standard regularization techniques:

1. **Input Layer**: 30 input neurons (matching 30 dataset features).
2. **Hidden Layer 1**: 32 units, ReLU activation + Batch Normalization + Dropout (0.2).
3. **Hidden Layer 2**: 16 units, ReLU activation.
4. **Hidden Layer 3**: 8 units, ReLU activation.
5. **Output Layer**: 1 unit, Sigmoid activation function producing probability output \(P(Y=1|X)\).

### Training Hyperparameters
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Binary Cross-Entropy (\(-\frac{1}{N}\sum [y\log(\hat{y}) + (1-y)\log(1-\hat{y})]\))
- **Batch Size**: 16
- **Epochs**: 50

---

## 4. Experimental Results
- **Test Loss**: ~0.08 - 0.12
- **Test Accuracy**: >97%
- **Area Under ROC Curve (AUC)**: >0.99

The script saves the loss and accuracy metrics visualization to `ann_results.png` and stores the trained model artifact to `ann_model.h5`.
