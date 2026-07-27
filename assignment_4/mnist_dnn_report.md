# Experiment 04: Implementation of Deep Neural Network (DNN) for Image Classification using MNIST

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 04 - Implementation of Deep Neural Network (DNN) for image classification using MNIST dataset

---

## 1. Executive Summary
This experiment implements a fully connected Deep Neural Network (DNN) architecture to classify handwritten digits (0 through 9) from the standard benchmark MNIST dataset. 

---

## 2. Dataset Specification
- **Dataset**: MNIST Handwritten Digit Dataset
- **Local Path**: `assignment_4/data/mnist.npz`
- **Training Set Size**: 60,000 images (28x28 grayscale pixels)
- **Testing Set Size**: 10,000 images (28x28 grayscale pixels)
- **Input Preprocessing**: Pixel intensity normalization to floating-point range \([0.0, 1.0]\).

---

## 3. DNN Architecture Specifications

```
Input Image (28x28 Grayscale)
      │
      ▼
Flatten Layer (784 Vector Inputs)
      │
      ▼
Dense Layer (512 Units, ReLU) + Batch Normalization + Dropout (0.2)
      │
      ▼
Dense Layer (256 Units, ReLU) + Batch Normalization + Dropout (0.2)
      │
      ▼
Dense Layer (128 Units, ReLU)
      │
      ▼
Dense Output Layer (10 Units, Softmax) ──> Predicted Class Probability (0-9)
```

---

## 4. Key Performance Metrics
- **Test Accuracy**: >98.0%
- **Loss Function**: Sparse Categorical Cross-Entropy
- **Optimizer**: Adam (\(\eta = 0.001\))
- **Artifacts Saved**: `mnist_dnn_results.png`, `mnist_predictions.png`, `mnist_dnn_model.h5`
