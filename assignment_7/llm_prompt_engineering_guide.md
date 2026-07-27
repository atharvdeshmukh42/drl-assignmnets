# Experiment 07: Introduction to Large Language Models (LLMs) & Prompt Engineering

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 07 - Introduction to Large Language Models (LLMs): Prompt engineering basics & Transformer-based text generation demo

---

## 1. Transformer Architecture Fundamentals

The Transformer architecture (Vaswani et al., 2017) discarded recurrent connections (RNNs/LSTMs) in favor of parallelized **Scaled Dot-Product Self-Attention**:

\[
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
\]

Where:
- \(Q\): Query matrix (\(N \times d_k\))
- \(K\): Key matrix (\(M \times d_k\))
- \(V\): Value matrix (\(M \times d_v\))
- \(\sqrt{d_k}\): Scaling factor preventing vanishing gradients in softmax for large vector dimensions.

---

## 2. Prompt Engineering Frameworks in Robotics

Prompt engineering is the practice of designing natural language prompts to guide LLMs toward accurate, structured outputs without updating model weights.

| Technique | Description | Ideal Robotics Use Case |
| :--- | :--- | :--- |
| **Zero-Shot Prompting** | Direct query with no in-context training examples | High-level domain classification |
| **Few-Shot Prompting** | Providing 2-5 example input/output pairs in prompt context | Converting natural speech commands into structured JSON actions for ROS node execution |
| **Chain-of-Thought (CoT)** | Explicitly prompting step-by-step reasoning steps | Multi-step robotic task planning and collision avoidance reasoning |

---

## 3. Demo Outputs & Code Artifacts
- Executable PyTorch Multi-Head Self-Attention script: `llm_transformer_demo.py`
- Prompt Engineering examples artifact: `prompt_engineering_output.txt`
