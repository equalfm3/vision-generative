"""FID (Fréchet Inception Distance) score computation for generation quality."""

import torch
import numpy as np
from typing import Optional
from scipy import linalg


def compute_statistics(features: np.ndarray):
    """Compute mean and covariance of feature vectors.

    Args:
        features: Feature matrix [N, D].

    Returns:
        Tuple of (mean [D], covariance [D, D]).
    """
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def compute_fid(
    real_features: np.ndarray,
    generated_features: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute FID between real and generated feature distributions.

    FID = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2*sqrt(Sigma_r * Sigma_g))

    Lower FID = better quality and diversity.

    Args:
        real_features: Features from real images [N, D].
        generated_features: Features from generated images [M, D].
        eps: Small constant for numerical stability.

    Returns:
        FID score (float).
    """
    mu_r, sigma_r = compute_statistics(real_features)
    mu_g, sigma_g = compute_statistics(generated_features)

    # Mean difference
    diff = mu_r - mu_g
    mean_term = diff @ diff

    # Covariance term
    covmean, _ = linalg.sqrtm(sigma_r @ sigma_g, disp=False)

    # Handle numerical issues
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_r.shape[0]) * eps
        covmean = linalg.sqrtm((sigma_r + offset) @ (sigma_g + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    cov_term = np.trace(sigma_r + sigma_g - 2 * covmean)

    return float(mean_term + cov_term)


@torch.no_grad()
def extract_features_simple(
    images: torch.Tensor,
    feature_dim: int = 2048,
) -> np.ndarray:
    """Extract simple features from images using adaptive pooling.

    This is a lightweight alternative to using InceptionV3.
    For proper FID, use a pretrained Inception network.

    Args:
        images: Image tensor [N, C, H, W] in [0, 1] range.
        feature_dim: Output feature dimension.

    Returns:
        Feature matrix [N, feature_dim].
    """
    # Simple feature extraction: flatten + PCA-like projection
    N = images.shape[0]

    # Resize to consistent size and flatten
    resized = torch.nn.functional.adaptive_avg_pool2d(images, (8, 8))
    flat = resized.reshape(N, -1).numpy()

    # Random projection to target dimension (deterministic seed)
    rng = np.random.RandomState(42)
    if flat.shape[1] > feature_dim:
        proj = rng.randn(flat.shape[1], feature_dim).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True)
        flat = flat @ proj
    elif flat.shape[1] < feature_dim:
        pad = np.zeros((N, feature_dim - flat.shape[1]), dtype=np.float32)
        flat = np.concatenate([flat, pad], axis=1)

    return flat


def evaluate_fid(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
) -> float:
    """Convenience function to compute FID between two image sets.

    Args:
        real_images: Real images [N, C, H, W].
        generated_images: Generated images [M, C, H, W].

    Returns:
        FID score.
    """
    # Normalize to [0, 1] if needed
    if real_images.min() < 0:
        real_images = (real_images + 1) / 2
    if generated_images.min() < 0:
        generated_images = (generated_images + 1) / 2

    real_feat = extract_features_simple(real_images)
    gen_feat = extract_features_simple(generated_images)

    fid = compute_fid(real_feat, gen_feat)
    print(f"FID Score: {fid:.2f}")
    return fid
