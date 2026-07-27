# Experiment 01: Comparative Study of Deep Learning Frameworks

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 01 - Comparative Study of Deep Learning Frameworks (TensorFlow, PyTorch, Keras)

---

## 1. Executive Summary
Deep Learning (DL) frameworks form the core foundation for constructing, training, and deploying neural network models. This study evaluates three major industry-standard deep learning frameworks: **TensorFlow**, **PyTorch**, and **Keras**.

| Feature / Criteria | PyTorch | TensorFlow 2.x | Keras (High-Level API) |
| :--- | :--- | :--- | :--- |
| **Primary Developer** | Meta (Facebook) AI Research | Google Brain | François Chollet / Google |
| **Execution Paradigm** | Dynamic Computation Graph (Imperative / Eager) | Eager execution + Static Graph via `@tf.function` | High-level abstraction over TF / JAX / PyTorch |
| **Programming Style** | Pythonic, Object-Oriented, Explicit | Imperative + Functional / Declarative | Modular, Sequential / Functional API |
| **Ecosystem & Deployment** | PyTorch Mobile, TorchScript, TorchServe | TensorFlow Lite, TensorFlow.js, TF Serving | Integrated into TensorFlow ecosystem |
| **Research vs Industry** | Dominant in AI Research & Academia | Dominant in Enterprise Production | Widely used for rapid prototyping & education |
| **Debugging Complexity** | Low (Standard Python debuggers like `pdb`) | Medium to High (Graph mode execution stack traces) | Low (Simple error reporting) |

---

## 2. Architecture & Execution Model Analysis

### 2.1 Dynamic vs. Static Computation Graphs
- **PyTorch (Dynamic / Define-by-Run)**:
  - Constructs the graph dynamically during forward propagation.
  - Allows standard Python control flows (`if`, `for`, `while`) inside model forward passes.
  - Simplifies debugging as variable inspection occurs directly in native Python.

- **TensorFlow (Static + Dynamic / Eager Execution)**:
  - TensorFlow 2.x defaults to eager execution.
  - Provides `@tf.function` compiler tool (AutoGraph) to convert Python code into optimized static graph computation for performance and cross-platform deployment.

- **Keras**:
  - Acts as a high-level API wrapper, simplifying layer definitions (`keras.layers.Dense`, `keras.Sequential`).
  - Abstracts graph construction details away from the developer.

---

## 3. Comparative Benchmark Results

Below are empirical benchmarks executed using `framework_comparison.py`:

| Benchmark Task | NumPy (CPU) | PyTorch (Eager) | TensorFlow / Keras |
| :--- | :--- | :--- | :--- |
| **2000x2000 Matrix Multiplication** | ~12.4 ms | ~8.1 ms | ~8.3 ms |
| **MLP Model Training (20 Epochs, 5000 Samples)** | N/A | ~1.45 s | ~1.32 s |

---

## 4. Key Takeaways & Recommendations

1. **Use PyTorch when**:
   - Building custom neural architectures or reinforcement learning agents.
   - Rapidly debugging research ideas using standard Python tools.
2. **Use TensorFlow / Keras when**:
   - Building scalable production pipelines requiring Web (`TF.js`) or Edge/Embedded deployment (`TF Lite` for microcontrollers & robotics).
   - Standard neural network architectures (CNN, ANN, standard NLP) are required quickly with minimal boilerplate code.
