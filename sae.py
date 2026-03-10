"""Minimal, self-contained PyTorch Sparse Autoencoder (SAE) on synthetic superposition activations.

Demonstrates:
- Synthetic activation vectors generated from sparse combinations of ground-truth concepts
  packed into a lower-dimensional residual stream (superposition: n_concepts > d_model).
- SparseAutoencoder supporting both TopK activation (default, avoiding L1 shrinkage bias)
  and classic ReLU + L1 sparsity regularization, with decoder-bias centering and unit-norm
  decoder columns (via parallel gradient projection before each optimizer step).
- Evaluation of reconstruction quality (MSE, explained variance), sparsity (L0, dead features),
  and ground-truth feature dictionary recovery (mean max cosine similarity).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_superposition_data(
    n_samples: int,
    d_model: int,
    n_concepts: int,
    active_k: int = 3,
    seed: int = 42,
    w_true: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic activations x = c @ W_true + noise with sparse positive concepts c."""
    g = torch.Generator().manual_seed(seed)
    if w_true is None:
        w_true = torch.randn(n_concepts, d_model, generator=g)
        w_true = F.normalize(w_true, dim=-1)

    c = torch.zeros(n_samples, n_concepts)
    for i in range(n_samples):
        idx = torch.randperm(n_concepts, generator=g)[:active_k]
        c[i, idx] = torch.empty(active_k).uniform_(0.5, 1.5, generator=g)

    noise = 0.02 * torch.randn(n_samples, d_model, generator=g)
    x = c @ w_true + noise
    return x, c, w_true


class SparseAutoencoder(nn.Module):
    """Sparse Autoencoder supporting TopK (top_k > 0) or ReLU + L1 (top_k=None)."""

    def __init__(self, d_model: int, d_sae: int, top_k: int | None = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.top_k = top_k

        self.W_enc = nn.Parameter(torch.empty(d_model, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

        nn.init.kaiming_uniform_(self.W_dec)
        self.renormalize_decoder_()
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.t())

    @torch.no_grad()
    def renormalize_decoder_(self) -> None:
        self.W_dec.copy_(F.normalize(self.W_dec, dim=-1, eps=1e-8))

    @torch.no_grad()
    def project_decoder_grad_(self) -> None:
        """Remove gradient component parallel to each decoder feature direction."""
        if self.W_dec.grad is None:
            return
        w = F.normalize(self.W_dec, dim=-1, eps=1e-8)
        parallel = (self.W_dec.grad * w).sum(dim=-1, keepdim=True) * w
        self.W_dec.grad.sub_(parallel)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        acts = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        if self.top_k is not None:
            vals, idx = torch.topk(acts, k=self.top_k, dim=-1)
            acts = torch.zeros_like(acts).scatter(-1, idx, vals)
        return acts

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        x_hat = self.decode(f)
        return x_hat, f


def evaluate_sae(
    sae: SparseAutoencoder,
    x: torch.Tensor,
    w_true: torch.Tensor,
) -> dict[str, float]:
    sae.eval()
    with torch.no_grad():
        x_hat, f = sae(x)
        mse = F.mse_loss(x_hat, x).item()
        total_var = (x - x.mean(dim=0, keepdim=True)).pow(2).sum().item()
        resid_var = (x - x_hat).pow(2).sum().item()
        explained_var = 1.0 - resid_var / max(total_var, 1e-8)

        active = f > 1e-5
        l0 = active.float().sum(dim=-1).mean().item()
        dead_features = int((active.sum(dim=0) == 0).sum().item())

        w_dec_norm = F.normalize(sae.W_dec, dim=-1)
        sim_matrix = w_true @ w_dec_norm.t()
        mean_max_cos = sim_matrix.max(dim=-1).values.mean().item()

    return {
        "mse": mse,
        "explained_var": explained_var,
        "l0": l0,
        "dead_features": dead_features,
        "mean_max_cos": mean_max_cos,
    }


def train_sae(top_k: int | None = 4) -> None:
    torch.manual_seed(0)

    d_model = 24
    n_concepts = 48  # 2x superposition
    d_sae = 96       # overcomplete dictionary
    l1_coef = 0.25 if top_k is None else 0.0
    batch_size = 128
    steps = 2000

    x_train, _, w_true = make_superposition_data(4096, d_model, n_concepts, active_k=3, seed=42)
    x_val, _, _ = make_superposition_data(512, d_model, n_concepts, active_k=3, seed=99, w_true=w_true)

    sae = SparseAutoencoder(d_model=d_model, d_sae=d_sae, top_k=top_k)
    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)

    mode = f"TopK(k={top_k})" if top_k is not None else f"ReLU+L1(l1={l1_coef})"
    print(f"Training SparseAutoencoder [{mode}] (d_model={d_model}, n_concepts={n_concepts}, d_sae={d_sae})")
    for step in range(1, steps + 1):
        sae.train()
        idx = torch.randint(0, x_train.size(0), (batch_size,))
        batch = x_train[idx]

        x_hat, f = sae(batch)
        recon_loss = (x_hat - batch).pow(2).sum(dim=-1).mean()
        sparsity_loss = (f * sae.W_dec.norm(dim=-1)).sum(dim=-1).mean() if l1_coef > 0 else 0.0
        loss = recon_loss + l1_coef * sparsity_loss

        opt.zero_grad()
        loss.backward()
        sae.project_decoder_grad_()
        opt.step()
        sae.renormalize_decoder_()

        if step == 1 or step % 500 == 0:
            metrics = evaluate_sae(sae, x_val, w_true)
            print(
                f"step {step:4d} | mse={metrics['mse']:.4f} | "
                f"exp_var={metrics['explained_var']:.3f} | "
                f"L0={metrics['l0']:.2f} | "
                f"dead={metrics['dead_features']}/{d_sae} | "
                f"feature_cos={metrics['mean_max_cos']:.3f}"
            )


if __name__ == "__main__":
    train_sae(top_k=4)
