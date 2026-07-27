# Experiment 06: Ethics and Responsible AI Module

**Course**: MDM-311-AUR: Deep & Reinforced Learning  
**Department**: Third Year Automation & Robotics Engineering (SPPU 2024 Pattern)  
**Assignment**: Experiment 06 - Ethics and Responsible AI Module (Bias identification, Fairness evaluation, Explainable AI)

---

## 1. Principles of Responsible AI in Robotics & Automation

As AI and Deep Learning models are deployed in safety-critical robotic automation and decision-making systems, ensuring **Ethics**, **Fairness**, **Transparency (Explainability)**, and **Accountability** is mandatory.

### Key Dimensions:
1. **Bias Identification**: Uncovering sampling, historical, or label bias present in raw datasets.
2. **Fairness Evaluation**: Measuring mathematical parity across protected demographic attributes (gender, age, ethnicity).
3. **Explainable AI (XAI)**: Providing human-interpretable explanations (e.g. SHAP, LIME, Grad-CAM feature attribution) for black-box neural networks.
4. **Ethical Implications in Autonomous Systems**: Safety guarantees, collision fallback protocols, and moral decision frameworks in self-driving vehicles and industrial robot manipulators.

---

## 2. Quantitative Fairness Metrics & Formulas

- **Statistical Parity Difference (SPD)**:
  \[
  \text{SPD} = P(\hat{Y}=1 \mid D=\text{unprivileged}) - P(\hat{Y}=1 \mid D=\text{privileged})
  \]
  *Ideal value: 0.0*

- **Disparate Impact Ratio (DIR)**:
  \[
  \text{DIR} = \frac{P(\hat{Y}=1 \mid D=\text{unprivileged})}{P(\hat{Y}=1 \mid D=\text{privileged})}
  \]
  *80% Rule: DIR \(\ge 0.80\) indicates acceptable non-discriminatory outcome.*

- **Equal Opportunity Difference (EOD)**:
  \[
  \text{EOD} = \text{TPR}_{\text{unprivileged}} - \text{TPR}_{\text{privileged}}
  \]
  *Ideal value: 0.0*

---

## 3. Findings & Visualization Artifacts
- `fairness_metrics.png`: Quantitative evaluation of disparate impact and demographic bias.
- `xai_feature_importance.png`: Feature attribution breakdown confirming model decision drivers.
