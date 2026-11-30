# Sparse Autoencoder (SAE)

Minimal, self-contained PyTorch implementation of a Sparse Autoencoder trained to recover ground-truth features from synthetic activations in superposition (`n_concepts > d_model`).

## Overview

```text
x (d_model=24) ──▶ [ (x - b_dec) @ W_enc + b_enc ] ──▶ ReLU ──▶ TopK / L1 ──▶ f (d_sae=96)
                                                                                   │
x_hat          ◀────────────────── [ f @ W_dec + b_dec ] ◀─────────────────────────┘
```

Under linear superposition, neural representations pack more concepts ($M = 48$) than available dimensions ($d = 24$). This script trains an overcomplete dictionary ($d_{\text{sae}} = 96$) to disentangle those directions and evaluates both reconstruction fidelity and recovery of the known ground-truth feature dictionary.

## Key Implementation Details (`sae.py`)

- **Synthetic Superposition Benchmark (`make_superposition_data`)**: Packs `48` unit-norm ground-truth concept vectors into `d_model = 24` ($2\times$ superposition; `4,096` train / `512` validation samples). Each sample activates `active_k = 3` concepts with coefficients $\sim \mathcal{U}(0.5, 1.5)$ plus Gaussian noise ($\sigma = 0.02$).
- **TopK & ReLU+L1 Modes (`SparseAutoencoder`)**:
  - **TopK (`top_k=4`, default)**: Enforces exact $L_0$ sparsity per sample without $L_1$ feature shrinkage bias.
  - **ReLU + L1 (`top_k=None`, `l1_coef=0.25`)**: Penalizes $\sum_i f_i \|W_{\text{dec}, i}\|_2$.
- **Decoder Geometry & Initialization**:
  - Decoder bias centering: subtracts `b_dec` before encoding and initializes `W_enc = W_dec.T`.
  - Unit-norm dictionary columns: `project_decoder_grad_()` removes gradient components parallel to decoder directions prior to each optimizer step, followed by `renormalize_decoder_()`.
- **Ground-Truth Dictionary Evaluation (`evaluate_sae`)**: Tracks MSE, explained variance, mean $L_0$, dead latents (`f <= 1e-5` on validation), and **mean max cosine similarity** (`feature_cos`) against the true generating dictionary.

## Quickstart

```bash
pip install -r requirements.txt
python sae.py
```

To run the `ReLU + L1` baseline instead of `TopK`:

```bash
python -c "import sae; sae.train_sae(top_k=None)"
```

## Observed Results (CPU, 2,000 steps)

| Mode | MSE | Explained Var | $L_0$ | Dead Features | Feature Cos |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TopK(k=4)` (default) | `0.0103` | `0.919` | `4.00` | `31 / 96` | `0.994` |
| `ReLU+L1(l1=0.25)` | `0.0114` | `0.911` | `10.74` | `0 / 96` | `0.986` |

Sample run (`python sae.py`):

```text
Training SparseAutoencoder [TopK(k=4)] (d_model=24, n_concepts=48, d_sae=96)
step    1 | mse=0.0869 | exp_var=0.318 | L0=4.00 | dead=0/96 | feature_cos=0.491
step  500 | mse=0.0120 | exp_var=0.906 | L0=4.00 | dead=25/96 | feature_cos=0.981
step 1000 | mse=0.0100 | exp_var=0.921 | L0=4.00 | dead=31/96 | feature_cos=0.994
step 1500 | mse=0.0103 | exp_var=0.919 | L0=4.00 | dead=34/96 | feature_cos=0.994
step 2000 | mse=0.0103 | exp_var=0.919 | L0=4.00 | dead=31/96 | feature_cos=0.994
```

## Repository Contents

- `sae.py` — synthetic superposition generator, `SparseAutoencoder`, evaluation, and training loop
- `requirements.txt` — Python dependencies (`torch`, `numpy`)
- `LICENSE` — MIT License
