"""
Dataset preparer for Assignment 7 (Robotic Natural Language Command Corpus).
Saves dataset to assignment_7/data/robot_commands.csv
"""

import os
import pandas as pd

def prepare_data():
    data_dir = "assignment_7/data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "robot_commands.csv")
    
    commands = [
        {"command": "Pick up the blue gear and place it on tray A", "intent": "pick_and_place", "target": "blue_gear"},
        {"command": "Move robot arm left by 10cm", "intent": "translate", "direction": "left"},
        {"command": "Grip cylinder with 50% force", "intent": "grip", "target": "cylinder"},
        {"command": "Rotate joint 3 by 45 degrees clockwise", "intent": "rotate", "joint": "joint_3"},
        {"command": "Navigate around obstacle at (2,3) to goal (5,5)", "intent": "navigate", "goal": "(5,5)"}
    ]

    df = pd.DataFrame(commands)
    df.to_csv(csv_path, index=False)
    print(f"Robotic NLP dataset saved to: {csv_path}")

if __name__ == "__main__":
    prepare_data()
