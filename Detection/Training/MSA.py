"""
MSA.py → Spectral Robustness Analysis (SRA)
------------------------------------------

Enhancements:
  ✔ Spectral Energy Drift (graph smoothness instability)
  ✔ Diffusion Stability Drift
  ✔ Backward-compatible cosine stability
"""

from __future__ import annotations
from typing import Any, Tuple, Optional
import torch
import torch.nn.functional as F


class MSAComputer:
    def __init__(
        self,
        device: torch.device,
        prompt_graph: Optional[Any] = None,   # 🆕 graph support
        anchor_bank: Optional[Any] = None,   # 🆕 for prompt embeddings
        shift_px: Tuple[int, int] = (1, 1),
        blur_kernel_size: int = 3,
        blur_sigma: float = 0.7,
        contrast_scale: float = 0.99,
        brightness_bias: float = 0.005,
        diffusion_alpha: float = 0.15,       # 🆕 diffusion strength
        eps: float = 1e-12,
    ):
        self.graph = prompt_graph
        self.anchors = anchor_bank
        self.shift_px = shift_px
        self.blur_kernel_size = blur_kernel_size
        self.blur_sigma = blur_sigma
        self.contrast_scale = contrast_scale
        self.brightness_bias = brightness_bias
        self.diffusion_alpha = diffusion_alpha
        self.device = device
        self.eps = eps

        self._gauss_kernel_2d = self._build_gaussian_kernel_2d(
            k=self.blur_kernel_size, sigma=self.blur_sigma, device=self.device
        )

        # cache graph artifacts if available
        if self.graph is not None:
            art = self.graph.artifacts()
            self.A = art.adjacency.to(self.device)
            deg = self.A.sum(dim=1)
            self.D_inv = torch.diag(1.0 / torch.clamp(deg, min=1e-6))
            self.L = art.laplacian.to(self.device)

        if self.anchors is not None:
            self.zT = self.anchors.get_prompt_embeddings().to(self.device)

    # =========================================================
    # Public API
    # =========================================================

    @torch.no_grad()
    def compute(self, images: torch.Tensor, zI: torch.Tensor, model: Any):
        images = images.to(self.device)
        zI = zI.to(self.device)

        # --- Perturbations ---
        x1 = self._perturb_shift(images)
        x2 = self._perturb_blur(images)
        x3 = self._perturb_contrast(images)

        z1 = self._encode_image(model, x1)
        z2 = self._encode_image(model, x2)
        z3 = self._encode_image(model, x3)

        # ===== Original cosine stability =====
        c1 = (zI * z1).sum(dim=1).clamp(-1, 1)
        c2 = (zI * z2).sum(dim=1).clamp(-1, 1)
        c3 = (zI * z3).sum(dim=1).clamp(-1, 1)

        cosine_stability = (c1 + c2 + c3) / 3.0

        # ===== Spectral robustness (if graph available) =====
        spectral_drift = torch.zeros_like(cosine_stability)
        diffusion_drift = torch.zeros_like(cosine_stability)

        if self.graph is not None and self.anchors is not None:
            spectral_drift = self._spectral_energy_drift(zI, z1, z2, z3)
            diffusion_drift = self._diffusion_drift(zI)

        # ===== Final metrics =====
        S = cosine_stability - spectral_drift
        D = spectral_drift + diffusion_drift

        return S, D

    # =========================================================
    # Spectral energy drift
    # =========================================================

    def _spectral_energy_drift(self, z, z1, z2, z3):
        s  = z  @ self.zT.T
        s1 = z1 @ self.zT.T
        s2 = z2 @ self.zT.T
        s3 = z3 @ self.zT.T

        E  = self._energy(s)
        E1 = self._energy(s1)
        E2 = self._energy(s2)
        E3 = self._energy(s3)

        drift = (torch.abs(E - E1) + torch.abs(E - E2) + torch.abs(E - E3)) / 3.0
        return drift

    def _energy(self, s):
        return torch.einsum("bi,ij,bj->b", s, self.L, s)

    # =========================================================
    # Diffusion drift
    # =========================================================

    def _diffusion_drift(self, z):
        s = z @ self.zT.T
        s_diff = (1 - self.diffusion_alpha) * s + self.diffusion_alpha * (s @ self.D_inv @ self.A)
        return torch.norm(s_diff - s, dim=1)

    # =========================================================
    # Perturbations
    # =========================================================

    def _perturb_shift(self, x):
        dy, dx = self.shift_px
        return torch.roll(x, shifts=(dy, dx), dims=(2, 3))

    def _perturb_blur(self, x):
        B, C, H, W = x.shape
        k = self._gauss_kernel_2d.to(x.dtype).repeat(C, 1, 1, 1)
        pad = self.blur_kernel_size // 2
        return F.conv2d(x, k, padding=pad, groups=C)

    def _perturb_contrast(self, x):
        return torch.clamp(x * self.contrast_scale + self.brightness_bias, 0.0, 1.0)

    def _encode_image(self, model, images):
        feats = model.encode_image(images)
        return F.normalize(feats, dim=-1)

    def _build_gaussian_kernel_2d(self, k, sigma, device):
        ax = torch.arange(k, device=device) - (k - 1) / 2.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, k, k)