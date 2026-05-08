"""
ARFStats.py (Graph-Conditioned & Diffusion-Smoothed)
---------------------------------------------------

Enhancements over standard ARF:
  1) Score clamping after ReLU
  2) Covariance shrinkage + regularization
  3) Stable inversion via pinv
  4) 🆕 Graph-Conditioned Residual (GC-ARF)
  5) 🆕 Diffusion-Smoothed Means

Mahalanobis:
  R_k(x) = (v - μ_k)^T Σ_k^{-1} (v - μ_k)

Graph-Conditioned Residual:
  R_k^GC(x) = R_k(x) + λ_g || φ_k(x) - mean_N(k) ||²
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# =========================================================
# Artifacts container
# =========================================================

@dataclass
class ARFArtifacts:
    mu: Dict[str, torch.Tensor]
    cov: Dict[str, torch.Tensor]
    inv_cov: Dict[str, torch.Tensor]
    counts: Dict[str, int]
    lambda_reg: float
    use_relu: bool
    score_clip_max: float
    shrinkage_alpha: float
    graph_lambda: float
    diffusion_beta: float


# =========================================================
# ARFStats
# =========================================================

class ARFStats:
    def __init__(
        self,
        model: Any,
        anchor_bank: Any,
        device: torch.device,
        prompt_graph: Optional[Any] = None,   # 🆕 graph support
        lambda_reg: float = 1e-3,
        use_relu: bool = True,
        score_clip_max: float = 2.0,
        shrinkage_alpha: float = 0.20,
        graph_lambda: float = 0.1,            # 🆕 graph residual weight
        diffusion_beta: float = 0.0,          # 🆕 mean diffusion weight
        eps: float = 1e-12,
    ):
        self.model = model
        self.anchors = anchor_bank
        self.device = device
        self.graph = prompt_graph

        self.lambda_reg = float(lambda_reg)
        self.use_relu = bool(use_relu)
        self.score_clip_max = float(score_clip_max)
        self.shrinkage_alpha = float(shrinkage_alpha)
        self.graph_lambda = float(graph_lambda)
        self.diffusion_beta = float(diffusion_beta)
        self.eps = float(eps)

        self.category_names: List[str] = list(self.anchors.category_names)
        self.category_to_indices = self.anchors.category_to_indices

        zT = self.anchors.get_prompt_embeddings()
        self.zT = zT.to(self.device, dtype=torch.float32)

        self.mu: Dict[str, torch.Tensor] = {}
        self.cov: Dict[str, torch.Tensor] = {}
        self.inv_cov: Dict[str, torch.Tensor] = {}
        self.counts: Dict[str, int] = {}

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    # =========================================================
    # Fit ARF statistics
    # =========================================================

    @torch.no_grad()
    def fit(
        self,
        train_loader: DataLoader,
        max_batches: Optional[int] = None,
        verbose: bool = True,
    ) -> ARFArtifacts:

        sum_vec: Dict[str, torch.Tensor] = {}
        sum_outer: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = {}

        for cat in self.category_names:
            d_k = len(self.category_to_indices[cat])
            sum_vec[cat] = torch.zeros((d_k,), device=self.device)
            sum_outer[cat] = torch.zeros((d_k, d_k), device=self.device)
            counts[cat] = 0

        for b_idx, batch in enumerate(train_loader):
            if max_batches is not None and b_idx >= max_batches:
                break

            images = batch[0].to(self.device)

            zI = self._encode_image(images)
            s = zI @ self.zT.T
            s = F.normalize(s, dim=1)

            if self.use_relu:
                s = F.relu(s)

            if self.score_clip_max > 0:
                s = torch.clamp(s, max=self.score_clip_max)

            for cat in self.category_names:
                idx = self.category_to_indices[cat]
                v = s[:, idx]

                sum_vec[cat] += v.sum(dim=0)
                sum_outer[cat] += v.T @ v
                counts[cat] += v.shape[0]

            if verbose and (b_idx + 1) % 50 == 0:
                print(f"[ARFStats] processed batches: {b_idx + 1}")

        # ===== Compute μ, Σ =====
        for cat in self.category_names:
            n = max(counts[cat], 1)
            mu = sum_vec[cat] / float(n)
            exx = sum_outer[cat] / float(n)
            cov = exx - torch.ger(mu, mu)

            # ===== Shrinkage =====
            alpha = self.shrinkage_alpha
            if alpha > 0:
                diag = torch.diag(torch.diag(cov))
                cov = (1 - alpha) * cov + alpha * diag

            # ===== Regularization =====
            d_k = cov.shape[0]
            cov = cov + self.lambda_reg * torch.eye(d_k, device=self.device)

            # ===== Diffusion-Smoothed Mean =====
            if self.graph is not None and self.diffusion_beta > 0:
                L = self.graph.laplacian().to(self.device)
                M = L.shape[0]
                I = torch.eye(M, device=self.device)

                full_mu = torch.zeros(M, device=self.device)
                idx = self.category_to_indices[cat]
                full_mu[idx] = mu

                smooth_mu = torch.linalg.solve(I + self.diffusion_beta * L, full_mu)
                mu = smooth_mu[idx]

            inv_cov = torch.linalg.pinv(cov)

            self.mu[cat] = mu.detach()
            self.cov[cat] = cov.detach()
            self.inv_cov[cat] = inv_cov.detach()
            self.counts[cat] = counts[cat]

        return ARFArtifacts(
            mu=self.mu,
            cov=self.cov,
            inv_cov=self.inv_cov,
            counts=self.counts,
            lambda_reg=self.lambda_reg,
            use_relu=self.use_relu,
            score_clip_max=self.score_clip_max,
            shrinkage_alpha=self.shrinkage_alpha,
            graph_lambda=self.graph_lambda,
            diffusion_beta=self.diffusion_beta,
        )

    # =========================================================
    # Graph-Conditioned Mahalanobis
    # =========================================================

    @torch.no_grad()
    def mahalanobis(self, category: str, vec: torch.Tensor) -> torch.Tensor:
        if category not in self.mu:
            return torch.tensor(0.0, device=self.device)

        mu = self.mu[category]
        inv_cov = self.inv_cov[category]
        v = vec.to(self.device, dtype=torch.float32)

        diff = v - mu
        base = (diff.unsqueeze(0) @ inv_cov @ diff.unsqueeze(1)).squeeze()

        # ===== Graph-conditioned residual =====
        if self.graph is not None and self.graph_lambda > 0:
            idx = self.category_to_indices[category]
            knn = self.graph.artifacts().knn_indices

            neigh_idx = knn[idx].reshape(-1)
            neigh_mean = self.zT[neigh_idx].mean(dim=0)
            vec_embed = self.zT[idx].mean(dim=0)

            graph_term = torch.norm(vec_embed - neigh_mean, p=2) ** 2
            base = base + self.graph_lambda * graph_term

        return base

    # =========================================================
    # Utilities
    # =========================================================

    def _encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.model.encode_image(images)
        return F.normalize(feats, dim=-1)

    # =========================================================
    # Save / Load
    # =========================================================
    def state_dict(self):

        return {
            "mu": {k: v.detach().cpu() for k, v in self.mu.items()},
            "cov": {k: v.detach().cpu() for k, v in self.cov.items()},
            "inv_cov": {k: v.detach().cpu() for k, v in self.inv_cov.items()},
            "counts": self.counts,

            "lambda_reg": self.lambda_reg,
            "use_relu": self.use_relu,
            "score_clip_max": self.score_clip_max,
            "shrinkage_alpha": self.shrinkage_alpha,
            "graph_lambda": self.graph_lambda,
            "diffusion_beta": self.diffusion_beta,
        }


    def load_state_dict(self, state):

        self.mu = {k: v.to(self.device) for k, v in state["mu"].items()}
        self.cov = {k: v.to(self.device) for k, v in state["cov"].items()}
        self.inv_cov = {k: v.to(self.device) for k, v in state["inv_cov"].items()}
        self.counts = state.get("counts", {})

        self.lambda_reg = state["lambda_reg"]
        self.use_relu = state["use_relu"]
        self.score_clip_max = state["score_clip_max"]
        self.shrinkage_alpha = state["shrinkage_alpha"]
        self.graph_lambda = state.get("graph_lambda", 0.1)
        self.diffusion_beta = state.get("diffusion_beta", 0.0)

        
    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)

        meta = {
            "counts": self.counts,
            "lambda_reg": self.lambda_reg,
            "use_relu": self.use_relu,
            "score_clip_max": self.score_clip_max,
            "shrinkage_alpha": self.shrinkage_alpha,
            "graph_lambda": self.graph_lambda,
            "diffusion_beta": self.diffusion_beta,
        }

        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        torch.save({k: v.cpu() for k, v in self.mu.items()}, os.path.join(folder, "mu.pt"))
        torch.save({k: v.cpu() for k, v in self.cov.items()}, os.path.join(folder, "cov.pt"))
        torch.save({k: v.cpu() for k, v in self.inv_cov.items()}, os.path.join(folder, "inv_cov.pt"))