# Neural Network Regularization

This repository contains a Jupyter notebook and utility code that explore **regularization techniques** in deep neural networks and their impact on overfitting, generalization, and decision boundaries.

The work is based on a 3-layer neural network trained on a noisy 2D classification dataset inspired by a football (soccer) strategy problem.

This is intended for **deep understanding and long-term reference**.

---

## Contents

- `Regularization.ipynb`
  - Step-by-step implementation of:
    - Baseline (non-regularized) model
    - L2 regularization
    - Dropout regularization
  - Visualizations of cost curves and decision boundaries
  - Train vs test accuracy comparisons

- `reg_utils.py`
  - Helper functions for:
    - Forward and backward propagation
    - Cost computation
    - Dataset loading
    - Prediction and visualization
  - Core neural network utilities used across experiments

- `README.md`
  - Overview and conceptual summary (this file)

---

## Problem Statement

You are tasked with helping the **French Football Federation** determine where a goalkeeper should kick the ball so that French players are more likely to win aerial duels.

Given a noisy **2D dataset** of past kick locations:

- **Blue points** → French player wins the header
- **Red points** → Opponent wins the header

The goal is to train a neural network that:

- Fits the data
- **Generalizes well** to unseen positions
- Avoids overfitting to noise

---

## Dataset Characteristics

- 2D input features (kick positions)
- Binary classification
- Moderately noisy
- Roughly separable by a diagonal boundary

This makes it an ideal dataset to study **overfitting vs regularization**.

---

## Neural Network Architecture

All experiments use the same fixed architecture:

- Input layer: 2 features
- Hidden layer 1: 20 units, ReLU
- Hidden layer 2: 3 units, ReLU
- Output layer: 1 unit, Sigmoid

Only the **regularization strategy** is changed.

---

## Models Studied

### 1. Non-Regularized Model (Baseline)

- No L2 penalty
- No dropout
- High flexibility

**Results:**

- Train accuracy ≈ 95%
- Test accuracy ≈ 91.5%

**Observation:**

- Decision boundary is overly complex
- Model fits noisy points → **overfitting**

---

### 2. L2 Regularization (Weight Decay)

#### Concept

Adds a penalty term to the cost function:

\[
J = J\_{\text{cross-entropy}} + \frac{\lambda}{2m} \sum_l \|W^{[l]}\|^2
\]

This discourages large weights and encourages simpler models.

#### Implementation Changes

- **Cost function**:
  - Added L2 penalty on `W1`, `W2`, `W3`
- **Backpropagation**:
  - Gradients modified with additional \(\lambda/m \cdot W\) terms

#### Results (λ = 0.7)

- Train accuracy ≈ 94%
- Test accuracy ≈ 93%

**Observations:**

- Decision boundary becomes smoother
- Reduced variance
- Slightly higher bias, better generalization

---

### 3. Dropout Regularization

#### Concept

Randomly disables neurons during training:

- Each neuron is kept with probability `keep_prob`
- Forces the network to rely on multiple redundant representations
- Effectively trains an ensemble of subnetworks

#### Key Rules

- Dropout applied **only during training**
- Same dropout masks used in forward & backward propagation
- Activations scaled by `1 / keep_prob` (inverted dropout)

#### Implementation Highlights

- Dropout applied to:
  - Hidden layer 1
  - Hidden layer 2
- Masks stored and reused during backpropagation

#### Results (`keep_prob = 0.86`)

- Train accuracy ≈ 93%
- Test accuracy ≈ 95%

**Observation:**

- Best generalization performance
- Strong resistance to overfitting

---

## Final Results Comparison

| Model             | Train Accuracy | Test Accuracy |
| ----------------- | -------------- | ------------- |
| No regularization | ~95%           | ~91.5%        |
| L2 regularization | ~94%           | ~93%          |
| Dropout           | ~93%           | ~95%          |

---

## Key Takeaways

- Overfitting is a major issue in flexible neural networks
- **Regularization intentionally hurts training accuracy**
- Lower training accuracy + higher test accuracy = success
- L2 regularization:
  - Shrinks weights
  - Smooths decision boundaries
- Dropout:
  - Reduces co-adaptation
  - Acts like model averaging
  - Often outperforms L2 in deep networks

---

## Best Practices Reinforced

- Always evaluate on a test/dev set
- Tune `λ` and `keep_prob` as hyperparameters
- Never apply dropout at test time
- Apply dropout in both forward **and** backward propagation
- Prefer simpler models unless data strongly supports complexity

---

## Prerequisites

- Python 3.x
- NumPy
- Matplotlib
- SciPy
- scikit-learn
- Jupyter Notebook

---

## Intended Use

This repository is ideal for:

- Revisiting regularization theory
- Debugging overfitting issues
- Building intuition about bias–variance tradeoff
- Serving as a conceptual and implementation reference

---

## Final Note

Regularization doesn’t just improve numbers —  
it makes your models **trustworthy** in the real world.
