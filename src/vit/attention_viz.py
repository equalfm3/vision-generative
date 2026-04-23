"""Attention map visualization for the Vision Transformer."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List
from pathlib import Path

from src.vit.model import VisionTransformer


def get_attention_maps(
    model: VisionTransformer,
    image: torch.Tensor,
    device: torch.device = torch.device("cpu"),
) -> List[np.ndarray]:
    """Extract attention maps from all layers for a single image.

    Args:
        model: Trained ViT model.
        image: Single image tensor [1, C, H, W] or [C, H, W].
        device: Device.

    Returns:
        List of attention maps, one per layer.
        Each is [num_heads, seq_len, seq_len].
    """
    model.eval()
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)

    with torch.no_grad():
        _, attentions = model(image, return_attention=True)

    return [attn[0].cpu().numpy() for attn in attentions]


def visualize_cls_attention(
    attention_maps: List[np.ndarray],
    img_size: int = 32,
    patch_size: int = 4,
    layer_idx: int = -1,
    head_idx: Optional[int] = None,
    original_image: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
):
    """Visualize attention from the CLS token to all patches.

    Args:
        attention_maps: List of attention maps from get_attention_maps.
        img_size: Original image size.
        patch_size: Patch size used by the model.
        layer_idx: Which layer to visualize (-1 for last).
        head_idx: Which head (None for mean across heads).
        original_image: Optional original image for overlay.
        save_path: Optional path to save the figure.
    """
    attn = attention_maps[layer_idx]  # [heads, seq, seq]
    num_patches_side = img_size // patch_size

    if head_idx is not None:
        # Single head
        cls_attn = attn[head_idx, 0, 1:]  # CLS attending to patches
        cls_attn = cls_attn.reshape(num_patches_side, num_patches_side)

        fig, axes = plt.subplots(1, 2 if original_image is not None else 1, figsize=(10, 5))
        if original_image is not None:
            axes[0].imshow(original_image)
            axes[0].set_title("Original")
            axes[0].axis("off")
            ax = axes[1]
        else:
            ax = axes if not isinstance(axes, np.ndarray) else axes[0]

        ax.imshow(cls_attn, cmap="viridis", interpolation="nearest")
        ax.set_title(f"CLS Attention (Layer {layer_idx}, Head {head_idx})")
        ax.axis("off")
    else:
        # All heads
        num_heads = attn.shape[0]
        cols = min(4, num_heads)
        rows = (num_heads + cols - 1) // cols
        if original_image is not None:
            rows += 1

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = np.array(axes).reshape(-1)

        start = 0
        if original_image is not None:
            axes[0].imshow(original_image)
            axes[0].set_title("Original")
            axes[0].axis("off")
            for i in range(1, cols):
                axes[i].axis("off")
            start = cols

        for h in range(num_heads):
            cls_attn = attn[h, 0, 1:]
            cls_attn = cls_attn.reshape(num_patches_side, num_patches_side)
            ax = axes[start + h]
            ax.imshow(cls_attn, cmap="viridis", interpolation="nearest")
            ax.set_title(f"Head {h}")
            ax.axis("off")

        for i in range(start + num_heads, len(axes)):
            axes[i].axis("off")

    plt.suptitle(f"CLS Token Attention — Layer {layer_idx}")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved attention visualization to {save_path}")

    plt.close()
    return fig
