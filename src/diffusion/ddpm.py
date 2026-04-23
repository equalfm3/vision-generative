"""DDPM forward (noising) and reverse (denoising) processes."""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple

from src.diffusion.scheduler import NoiseSchedule, extract


class DDPM:
    """Denoising Diffusion Probabilistic Model.

    Implements the forward process (adding noise) and reverse process
    (denoising) for training and sampling.

    Args:
        model: U-Net noise prediction model.
        schedule: Precomputed noise schedule.
        device: Device for computation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        schedule: NoiseSchedule,
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model
        self.schedule = schedule
        self.device = device

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward process: add noise to x_start at timestep t.

        q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)

        Args:
            x_start: Clean images [batch, C, H, W].
            t: Timesteps [batch].
            noise: Optional pre-generated noise.

        Returns:
            Tuple of (noisy_images, noise).
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = extract(self.schedule.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = extract(self.schedule.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        x_noisy = sqrt_alpha * x_start + sqrt_one_minus_alpha * noise
        return x_noisy, noise

    def compute_loss(
        self,
        x_start: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the training loss (simplified MSE on predicted noise).

        Args:
            x_start: Clean images [batch, C, H, W].
            t: Optional timesteps (random if not provided).

        Returns:
            Scalar loss value.
        """
        batch_size = x_start.shape[0]

        if t is None:
            t = torch.randint(0, self.schedule.num_timesteps, (batch_size,), device=self.device)

        x_noisy, noise = self.q_sample(x_start, t)
        predicted_noise = self.model(x_noisy, t)

        loss = F.mse_loss(predicted_noise, noise)
        return loss

    @torch.no_grad()
    def p_sample(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Single reverse step: denoise x_t to x_{t-1}.

        Args:
            x: Noisy image at timestep t.
            t: Current timestep [batch].

        Returns:
            Denoised image at timestep t-1.
        """
        # Predict noise
        predicted_noise = self.model(x, t)

        # Compute mean
        sqrt_recip_alpha = extract(self.schedule.sqrt_recip_alphas, t, x.shape)
        beta = extract(self.schedule.betas, t, x.shape)
        sqrt_one_minus_alpha = extract(self.schedule.sqrt_one_minus_alphas_cumprod, t, x.shape)

        mean = sqrt_recip_alpha * (x - beta * predicted_noise / sqrt_one_minus_alpha)

        # Add noise (except at t=0)
        if t[0] > 0:
            posterior_var = extract(self.schedule.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return mean + torch.sqrt(posterior_var) * noise
        else:
            return mean

    @torch.no_grad()
    def sample(
        self,
        shape: Tuple[int, ...],
        return_intermediates: bool = False,
    ):
        """Generate images by running the full reverse process.

        Args:
            shape: Shape of images to generate (batch, C, H, W).
            return_intermediates: If True, return images at each step.

        Returns:
            Generated images [batch, C, H, W].
            Optionally, list of intermediate images.
        """
        self.model.eval()
        x = torch.randn(shape, device=self.device)
        intermediates = []

        for i in reversed(range(self.schedule.num_timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            x = self.p_sample(x, t)

            if return_intermediates and i % (self.schedule.num_timesteps // 10) == 0:
                intermediates.append(x.cpu().clone())

        if return_intermediates:
            return x, intermediates
        return x
