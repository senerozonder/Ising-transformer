# Attention to Order: Transformers Discover Phase Transitions via Learnability

**Author:** Şener Özönder  
**Affiliation:** Institute for Data Science & Artificial Intelligence, Boğaziçi University, İstanbul, Türkiye  
**Contact:** [sener.ozonder@bogazici.edu.tr](mailto:sener.ozonder@bogazici.edu.tr)  
**Preprint:** [arXiv:2510.07401v1](https://arxiv.org/abs/2510.07401v1)

---

## Overview

This repository contains the implementation and analysis code accompanying the paper *"Attention to Order: Transformers Discover Phase Transitions via Learnability"*.  
The work introduces **learnability** as a **universal, data-driven criterion** for identifying phase transitions in many-body systems, using self-supervised transformers trained on **Monte Carlo generated configurations** of the two-dimensional Ising model.

The central idea is that the ability of a transformer to efficiently **learn structure from microscopic states**—manifested as reduced training loss and structured attention patterns—can serve as a **marker of order–disorder transitions**. Disordered phases resist learning, while ordered phases exhibit enhanced learnability.

---

## Methods

- **Model:** Encoder-only Transformer  
  - Sequence length: 6400 (flattened 80×80 lattice)  
  - Embedding dimension: 128  
  - 1 layer, 4 attention heads  
  - Feed-forward dimension: 512  
  - Activation: ReLU  
  - Masking fraction: 6%  
  - Loss: Binary cross-entropy  
  - Optimizer: Adam, learning rate = 2×10⁻⁵  
  - Training epochs: 5 per temperature

- **Dataset:**  
  Monte Carlo generated 2D Ising configurations (J=1)  
  - 29 temperatures: T ∈ [1.6, 20]  
  - 100 independent configurations per temperature  
  - Configurations sampled from Boltzmann distribution  

- **Unsupervised diagnostics:**  
  - Temperature dependence of final training loss  
  - Shannon entropy of attention-head matrices

---


## Running Experiments

### 1. Train transformer across temperature range
```bash
python train_transformer.py
```

### 2. Compute and plot training loss vs. temperature
```bash
python loss_vs_temperature.py
```

### 3. Analyze attention entropy
```bash
python attention_analysis.py
```

---

## Citation

If you use this code or build upon the ideas presented here, please cite:

```
@article{ozonder2025attention,
  title={Attention to Order: Transformers Discover Phase Transitions via Learnability},
  author={Özönder, Şener},
  journal={arXiv preprint arXiv:2510.07401},
  year={2025}
}
```

---
