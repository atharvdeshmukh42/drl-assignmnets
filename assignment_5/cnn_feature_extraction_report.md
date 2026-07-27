# Experiment 05: Feature Extraction and Visualization using CNN

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 05 - Feature extraction and visualization using Convolutional Neural Network (CNN)

---

## 1. Theoretical Overview
Convolutional Neural Networks (CNNs) process spatial grid data (like images) through localized receptive fields and shared translation-invariant weight kernels. 

### Spatial Hierarchy of Feature Representation
1. **Low-Level Features (Early Layers - Conv1)**: Detect local edge orientations, simple gradients, blobs, and high-frequency spatial transitions.
2. **Mid-Level Features (Intermediate Layers - Conv2)**: Combine simple edges into geometric primitives, curves, corners, and texture patterns.
3. **High-Level Features (Deep Dense Layer Embeddings)**: Represent high-level semantic abstractions (entire digit topologies or object parts) independent of minor translation or rotation.

---

## 2. Experimental Setup & Results
- **Dataset**: MNIST Handwritten Digit Images (28x28x1)
- **Extracted Feature Maps**:
  - `Conv_1` (32 filters, 26x26 output size): Captures line segments and stroke edges.
  - `Conv_2` (64 filters, 11x11 output size): Captures loop intersections and stroke terminations.
- **Dimensionality Reduction (t-SNE)**:
  - 64-dimensional dense feature vectors extracted prior to classification.
  - Reduced to 2D using t-SNE (perplexity=30).
  - Demonstrates clear linear separability of distinct digit classes in latent space.

Visual outputs saved at:
- `assignment_5/cnn_feature_maps.png`
- `assignment_5/tsne_feature_embeddings.png`
