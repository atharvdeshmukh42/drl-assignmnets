"""
Experiment 03: Performance Analysis of Activation Functions
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script performs empirical benchmarking and gradient flow analysis of:
- Rectified Linear Unit (ReLU)
- Sigmoid Function
- Hyperbolic Tangent (Tanh)
- Softmax (Output activation)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("==================================================================")
print(" EXPERIMENT 03: ACTIVATION FUNCTION PERFORMANCE & GRADIENT STUDY ")
print("==================================================================")

# Set random seed
torch.manual_seed(42)
np.random.seed(42)

# Generate synthetic non-linear dataset
X, y = make_classification(n_samples=2000, n_features=40, n_informative=25, 
                           n_classes=2, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_test_scaled = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# Deep Multi-layer Network to study Vanishing Gradients across activations
class DeepNet(nn.Module):
    def __init__(self, activation_name='relu', num_layers=5, hidden_dim=64):
        super().__init__()
        self.num_layers = num_layers
        self.activation_name = activation_name.lower()
        
        if self.activation_name == 'relu':
            self.act = nn.ReLU()
        elif self.activation_name == 'sigmoid':
            self.act = nn.Sigmoid()
        elif self.activation_name == 'tanh':
            self.act = nn.Tanh()
        else:
            raise ValueError(f"Unsupported activation: {activation_name}")
            
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(40, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Linear(hidden_dim, 1)
        self.sigmoid_out = nn.Sigmoid()

    def forward(self, x):
        for layer in self.layers:
            x = self.act(layer(x))
        return self.sigmoid_out(self.out(x))

def train_and_track_gradients(activation_name, epochs=60):
    model = DeepNet(activation_name=activation_name, num_layers=6, hidden_dim=64)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    train_losses = []
    first_layer_grads = [] # Track gradient magnitude of layer 0 (input layer)
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(X_train_scaled)
        loss = criterion(preds, y_train_tensor)
        loss.backward()
        
        # Capture average gradient norm of first layer
        grad_norm = model.layers[0].weight.grad.abs().mean().item()
        first_layer_grads.append(grad_norm)
        
        optimizer.step()
        train_losses.append(loss.item())
        
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_scaled)
        acc = ((test_preds >= 0.5).float() == y_test_tensor).float().mean().item()
        
    return train_losses, first_layer_grads, acc

activations = ['relu', 'sigmoid', 'tanh']
results = {}

for act in activations:
    losses, grads, accuracy = train_and_track_gradients(act, epochs=60)
    results[act] = {'loss': losses, 'grad': grads, 'acc': accuracy}
    print(f"Activation: {act.upper():<8} | Final Loss: {losses[-1]:.4f} | Test Accuracy: {accuracy*100:.2f}% | Final Layer1 Grad: {grads[-1]:.6f}")

# Plotting Loss Convergence and Gradient Magnitude
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = {'relu': '#4CAF50', 'sigmoid': '#F44336', 'tanh': '#2196F3'}

# Plot 1: Loss Convergence
for act in activations:
    axes[0].plot(results[act]['loss'], label=f"{act.upper()} (Acc: {results[act]['acc']*100:.1f}%)", 
                 color=colors[act], linewidth=2)
axes[0].set_title("Training Loss Convergence across Activation Functions")
axes[0].set_xlabel("Epochs")
axes[0].set_ylabel("Binary Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(True)

# Plot 2: Gradient Flow Analysis (Vanishing Gradient Demonstration)
for act in activations:
    axes[1].plot(results[act]['grad'], label=f"{act.upper()} Layer 1 Grad Norm", 
                 color=colors[act], linewidth=2)
axes[1].set_title("First Layer Gradient Norm (Vanishing Gradient Study)")
axes[1].set_xlabel("Epochs")
axes[1].set_ylabel("Mean Gradient Magnitude")
axes[1].set_yscale('log') # Log scale for gradient clear view
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plot_path = "assignment_3/activation_comparison.png"
plt.savefig(plot_path, dpi=300)
print(f"\nActivation comparison plots saved to: {plot_path}")
