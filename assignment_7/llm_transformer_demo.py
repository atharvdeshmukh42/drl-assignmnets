"""
Experiment 07: Introduction to Large Language Models (LLMs) & Prompt Engineering
Savitribai Phule Pune University (SPPU) - Third Year Automation & Robotics
MDM-311-AUR: Deep & Reinforced Learning

This script demonstrates:
1. Transformer Self-Attention Mechanism Implementation (PyTorch)
2. Prompt Engineering Paradigms (Zero-Shot, Few-Shot, Chain-of-Thought)
3. Text Generation Pipeline using Transformers
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

print("==================================================================")
print(" EXPERIMENT 07: LARGE LANGUAGE MODELS (LLMs) & PROMPT ENGINEERING ")
print("==================================================================")

# --- 1. PyTorch Scaled Dot-Product Multi-Head Self-Attention Implementation ---
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model=64, num_heads=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        Q = self.q_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention Scores: Softmax( (Q K^T) / sqrt(d_k) )
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        
        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_linear(output), attn_weights

print("1. Instantiating PyTorch Multi-Head Self-Attention Module...")
attn_module = ScaledDotProductAttention(d_model=64, num_heads=4)
sample_tokens = torch.randn(1, 10, 64) # Batch size=1, Sequence length=10, Dimension=64
out_tokens, weights = attn_module(sample_tokens)
print(f"Input Shape : {sample_tokens.shape}")
print(f"Output Shape: {out_tokens.shape}")
print(f"Attention Weights Matrix Shape: {weights.shape}\n")

# --- 2. Demonstration of Prompt Engineering Strategies for Robotic Command Parsing ---

prompts_demo = {
    "Zero-Shot": {
        "description": "Directly instructing the LLM without giving prior examples.",
        "prompt": "Task: Classify robotic action.\nInput: 'Pick up the blue gear and place it on tray A'\nAction Output:"
    },
    "Few-Shot": {
        "description": "Providing sample input-output pairs before target query.",
        "prompt": (
            "Task: Convert natural language command into robot action JSON.\n"
            "Example 1: 'Move robot arm left by 10cm' -> {\"action\": \"translate\", \"direction\": \"left\", \"distance_cm\": 10}\n"
            "Example 2: 'Grip cylinder with 50% force' -> {\"action\": \"grip\", \"target\": \"cylinder\", \"force_pct\": 50}\n"
            "Target Input: 'Pick up the red block from conveyor'\n"
            "Target Output:"
        )
    },
    "Chain-of-Thought (CoT)": {
        "description": "Prompting step-by-step reasoning before outputting final answer.",
        "prompt": (
            "Task: Robotic path navigation plan.\n"
            "Environment: Obstacle at (2,3). Goal at (5,5). Current location (0,0).\n"
            "Instruction: Let's think step-by-step.\n"
            "Step 1: Identify starting point (0,0) and target (5,5).\n"
            "Step 2: Check straight-line path (0,0)->(5,5) intersects obstacle (2,3).\n"
            "Step 3: Waypoint route around obstacle: (0,0) -> (0,3) -> (4,3) -> (5,5).\n"
            "Final Waypoint Path:"
        )
    }
}

print("2. PROMPT ENGINEERING PARADIGMS DEMONSTRATION:\n")
for name, data in prompts_demo.items():
    print(f"=== {name} Prompting ===")
    print(f"Strategy: {data['description']}")
    print(f"Formatted Prompt Text:\n{data['prompt']}")
    print("-" * 50)

# Save prompt engineering output demo text
with open("assignment_7/prompt_engineering_output.txt", "w") as f:
    f.write("EXPERIMENT 07: PROMPT ENGINEERING & LLM DEMONSTRATION\n\n")
    for name, data in prompts_demo.items():
        f.write(f"=== {name} Prompting ===\n{data['prompt']}\n\n")

print("\nPrompt engineering demo saved to assignment_7/prompt_engineering_output.txt")
