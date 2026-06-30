# Scaling Laws for Neural Language Models
### CSOC'26 NLP Track Capstone Project

This project is a replication study of the landmark paper **"Scaling Laws for Neural Language Models"** by Kaplan et al. (2020). The objective is to investigate how language modeling performance scales with model size and dataset size by implementing a decoder-only Transformer from scratch and reproducing the core scaling law experiments.

---

## Project Objectives

The project consists of two major stages:

### Level 1: Transformer Implementation

A decoder-only autoregressive Transformer was implemented entirely from scratch in PyTorch without using high-level modules such as `torch.nn.Transformer` or `nn.MultiheadAttention`.

The implementation includes:

- Token Embeddings
- Learnable Positional Embeddings
- Causal Multi-Head Self-Attention
- Position-wise Feed Forward Network
- Pre-Layer Normalization
- Residual Connections
- Weight-Tied Language Modeling Head

The implementation was verified through:

- Tensor dimension verification
- Causal mask verification
- Gradient causality verification
- Single-batch overfitting

---

### Level 2: Scaling Law Replication

Two controlled experiments were performed.

#### Parameter Scaling

Three Transformer models of increasing size were trained while keeping all optimization hyperparameters identical.

| Model | Layers | Hidden Size | Heads |
|-------|--------|-------------|-------|
| Tiny | 2 | 64 | 2 |
| Small | 4 | 128 | 4 |
| Medium | 6 | 256 | 8 |

---

#### Data Scaling

The Small model was trained using four different fractions of the training dataset:

- 10%
- 25%
- 50%
- 100%

Validation losses from both experiments were fitted in log-log space using linear regression to estimate the empirical scaling exponents.

---

## Experimental Setup

Dataset:
- Tiny Shakespeare (Character-Level)

Optimizer:
- AdamW

Learning Rate:
- 3 × 10⁻⁴

Batch Size:
- 32

Dropout:
- 0.1

Training Steps:
- 3000

Train/Validation Split:
- 90/10

---

## Experimental Results

### Parameter Scaling

| Model | Non-Embedding Parameters | Best Validation Loss |
|--------|-------------------------:|---------------------:|
| Tiny | 99,712 | 2.4307 |
| Small | 791,808 | 2.2726 |
| Medium | 4,734,464 | 2.1997 |

---

### Data Scaling

| Dataset | Training Tokens | Best Validation Loss |
|---------|----------------:|---------------------:|
| 10% | 100,385 | 2.5804 |
| 25% | 250,963 | 2.5308 |
| 50% | 501,927 | 2.4917 |
| 100% | 1,003,854 | 2.4775 |

---

### Estimated Scaling Exponents

- αₙ = **0.0260**
- αᴅ = **0.0183**
- γ = **1.426**

Although these values differ from those reported by Kaplan et al., the experiments successfully reproduce the qualitative trend that increasing model size and training data improves language modeling performance.

---

## Running the Project

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python train_scaling.py
```

Generate scaling plots:

```bash
python plot_scaling.py
```

Run verification tests:

```bash
python verify_model.py
```

---

## References

1. Kaplan, J., et al. *Scaling Laws for Neural Language Models*. OpenAI, 2020.

2. Vaswani, A., et al. *Attention Is All You Need*. NeurIPS, 2017.

3. Raschka, S. *Build a Large Language Model (From Scratch)*. Manning Publications, 2024.

---

## Acknowledgements

This project was completed as part of the **CSOC'26 NLP Track Capstone Project**. The implementation follows the methodology described in the original scaling laws paper while adapting the experiments to a compute-constrained environment.