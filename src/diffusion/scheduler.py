"""Noise scheduling for Denoising Diffusion Probabilistic Models (DDPM)."""

import torch
import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class NoiseSchedule:
    """Precomputed noise schedule values."""
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    sqrt_recip_alphas: torch.Tensor
    posterior_variance: torch.Tensor
    num_timesteps: int


def linear_schedule(num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> NoiseSchedule:
    """Linear beta schedule as in the original DDPM paper."""
    betas = torch.linspace(beta_start, beta_end, num_timesteps)
    return _build_schedule(betas, num_timesteps)


def cosine_schedule(num_timesteps: int = 1000, s: float = 0.008) -> NoiseSchedule:
    """Cosine beta schedule (Nichol & Dhariwal, 2021). Smoother noise progression."""
    steps = torch.arange(num_timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / num_timesteps) + s) / (1 + s) * (np.pi / 2)) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clamp(betas, 0.0001, 0.9999).float()
    return _build_schedule(betas, num_timesteps)


def _build_schedule(betas: torch.Tensor, num_timesteps: int) -> NoiseSchedule:
    """Build all derived schedule values from betas."""
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])

    return NoiseSchedule(
        betas=betas,
        alphas=alphas,
        alphas_cumprod=alphas_cumprod,
        alphas_cumprod_prev=alphas_cumprod_prev,
        sqrt_alphas_cumprod=torch.sqrt(alphas_cumprod),
        sqrt_one_minus_alphas_cumprod=torch.sqrt(1.0 - alphas_cumprod),
        sqrt_recip_alphas=torch.sqrt(1.0 / alphas),
        posterior_variance=betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        num_timesteps=num_timesteps,
    )


def extract(schedule_val: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    """Extract values from a schedule at timestep t, broadcast to x_shape.

    Args:
        schedule_val: 1D tensor of schedule values [T].
        t: Timestep indices [batch].
        x_shape: Shape to broadcast to.

    Returns:
        Values at timestep t, shaped for broadcasting with x.
    """
    batch_size = t.shape[0]
    out = schedule_val.to(t.device).gather(0, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
