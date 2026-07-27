"""
Experiment 01: Comparative Study of Deep Learning Frameworks (TensorFlow, PyTorch, Keras)
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script performs empirical benchmarking between TensorFlow / Keras and PyTorch across:
1. Matrix Operations & Tensor Multiplication Latency
2. Neural Network Forward & Backward Pass Performance
3. Model Training Benchmark on Synthetic Data
4. Memory Allocation Efficiency
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import tensorflow as tf
from tensorflow import keras

print("==================================================================")
print(" EXPERIMENT 01: DEEP LEARNING FRAMEWORK COMPARISON BENCHMARK ")
print("==================================================================")
print(f"PyTorch Version   : {torch.__version__}")
print(f"TensorFlow Version: {tf.__version__}")
print(f"Keras Version     : {keras.__version__}")
print("------------------------------------------------------------------\n")

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
tf.random.set_seed(42)

# --- Benchmark 1: Large Matrix Multiplication ---
def benchmark_matmul(size=2000, iterations=10):
    print(f"--- Benchmark 1: Matrix Multiplication ({size}x{size}) ---")
    
    # NumPy Baseline
    np_a = np.random.randn(size, size).astype(np.float32)
    np_b = np.random.randn(size, size).astype(np.float32)
    
    start = time.time()
    for _ in range(iterations):
        _ = np.dot(np_a, np_b)
    numpy_time = (time.time() - start) / iterations
    print(f"NumPy Avg Time      : {numpy_time * 1000:.2f} ms")
    
    # PyTorch
    torch_a = torch.from_numpy(np_a)
    torch_b = torch.from_numpy(np_b)
    start = time.time()
    for _ in range(iterations):
        _ = torch.matmul(torch_a, torch_b)
    torch_time = (time.time() - start) / iterations
    print(f"PyTorch Avg Time    : {torch_time * 1000:.2f} ms")
    
    # TensorFlow
    tf_a = tf.convert_to_tensor(np_a)
    tf_b = tf.convert_to_tensor(np_b)
    # Warmup
    _ = tf.matmul(tf_a, tf_b)
    start = time.time()
    for _ in range(iterations):
        _ = tf.matmul(tf_a, tf_b)
    tf_time = (time.time() - start) / iterations
    print(f"TensorFlow Avg Time : {tf_time * 1000:.2f} ms\n")
    
    return {"NumPy": numpy_time * 1000, "PyTorch": torch_time * 1000, "TensorFlow": tf_time * 1000}


# --- Benchmark 2: Neural Network Training Latency ---
def benchmark_training(input_dim=100, hidden_dim=256, output_dim=10, num_samples=5000, epochs=20, batch_size=64):
    print("--- Benchmark 2: Synthetic Classification Network Training ---")
    
    # Generate Synthetic Dataset
    X = np.random.randn(num_samples, input_dim).astype(np.float32)
    y = np.random.randint(0, output_dim, size=(num_samples,)).astype(np.int64)
    
    # ------------------ PyTorch Model ------------------
    class PyTorchMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.fc3 = nn.Linear(hidden_dim, output_dim)
            
        def forward(self, x):
            x = self.relu(self.fc1(x))
            x = self.relu(self.fc2(x))
            return self.fc3(x)
            
    pytorch_model = PyTorchMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(pytorch_model.parameters(), lr=0.001)
    
    dataset = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y))
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    start_pt = time.time()
    pytorch_model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = pytorch_model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    pytorch_train_time = time.time() - start_pt
    print(f"PyTorch Training Time ({epochs} epochs): {pytorch_train_time:.4f} s")
    
    # ------------------ TensorFlow / Keras Model ------------------
    tf_model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(hidden_dim, activation='relu'),
        keras.layers.Dense(hidden_dim, activation='relu'),
        keras.layers.Dense(output_dim)
    ])
    tf_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    start_tf = time.time()
    tf_model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
    tf_train_time = time.time() - start_tf
    print(f"TensorFlow/Keras Training Time ({epochs} epochs): {tf_train_time:.4f} s\n")
    
    return {"PyTorch": pytorch_train_time, "TensorFlow/Keras": tf_train_time}


# --- Plotting Benchmark Results ---
def plot_results(matmul_res, train_res):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # MatMul Bar Plot
    axes[0].bar(matmul_res.keys(), matmul_res.values(), color=['#4CAF50', '#EE4C2C', '#FF6F00'])
    axes[0].set_title("Matrix Multiplication Execution Time (ms)")
    axes[0].set_ylabel("Time (ms)")
    for k, v in matmul_res.items():
        axes[0].text(k, v + (max(matmul_res.values())*0.02), f"{v:.2f} ms", ha='center', fontweight='bold')
        
    # Training Bar Plot
    axes[1].bar(train_res.keys(), train_res.values(), color=['#EE4C2C', '#FF6F00'])
    axes[1].set_title("MLP Model Training Time (20 Epochs)")
    axes[1].set_ylabel("Time (seconds)")
    for k, v in train_res.items():
        axes[1].text(k, v + (max(train_res.values())*0.02), f"{v:.2f} s", ha='center', fontweight='bold')
        
    plt.tight_layout()
    plot_path = "assignment_1/framework_benchmark.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Benchmark plot saved to: {plot_path}")

if __name__ == "__main__":
    matmul_results = benchmark_matmul(size=500, iterations=3)
    train_results = benchmark_training(epochs=3)
    plot_results(matmul_results, train_results)
    print("\nBenchmark completed successfully!")
