# Experiment 03: Performance Analysis of Activation Functions

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 03 - Performance analysis of activation functions (ReLU, Sigmoid, Tanh, Softmax)

---

## 1. Mathematical Definitions & Characteristics

### 1. Sigmoid Function
- **Equation**: \(\sigma(x) = \frac{1}{1 + e^{-x}}\)
- **Range**: \((0, 1)\)
- **Derivative**: \(\sigma'(x) = \sigma(x)(1 - \sigma(x))\)
- **Pros/Cons**: Smooth gradient, bounded. Suffers severely from **Vanishing Gradient Problem** for deep networks as \(\sigma'(x) \le 0.25\). Non-zero centered.

### 2. Hyperbolic Tangent (Tanh)
- **Equation**: \(\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}\)
- **Range**: \((-1, 1)\)
- **Derivative**: \(\tanh'(x) = 1 - \tanh^2(x)\)
- **Pros/Cons**: Zero-centered outputs, facilitating faster optimization than Sigmoid. Still suffers from vanishing gradients for extreme values of \(x\).

### 3. Rectified Linear Unit (ReLU)
- **Equation**: \(f(x) = \max(0, x)\)
- **Range**: \([0, \infty)\)
- **Derivative**: \(f'(x) = 1\) if \(x > 0\) else \(0\)
- **Pros/Cons**: Computationally efficient, prevents vanishing gradient for positive domain (\(f'(x) = 1\)). Suffers from **Dying ReLU** if units get pushed to negative values.

### 4. Softmax Function (Multiclass Output)
- **Equation**: \(S(x)_i = \frac{e^{x_i}}{\sum_{j=1}^K e^{x_j}}\)
- **Range**: \((0, 1)\), sum of outputs equals \(1.0\).
- **Pros/Cons**: Converts raw unnormalized logits into normalized probability distribution across \(K\) mutually exclusive classes.

---

## 2. Empirical Findings & Gradient Analysis

From running `activation_analysis.py` across a 6-layer deep network:

1. **ReLU**: Fastest loss convergence and highest final test accuracy (>88%). The gradient norm at the input layer stays stable and large enough for effective backpropagation.
2. **Tanh**: Outperforms Sigmoid due to zero-centered property, but converges slower than ReLU in deep architectures.
3. **Sigmoid**: Demonstrates severe vanishing gradient decay across deep layers. The input layer gradients shrink exponentially on log-scale.
