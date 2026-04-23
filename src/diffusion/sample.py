"""Image sampling / generation from a trained DDPM model."""

import argparse
import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path

from src.diffusion.unet import UNet
from src.diffusion.ddpm import DDPM
from src.diffusion.scheduler import cosine_schedule, linear_schedule


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a [-1, 1] tensor to a PIL image."""
    img = tensor.clamp(-1, 1)
    img = (img + 1) / 2 * 255  # Scale to [0, 255]
    img = img.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    return Image.fromarray(img)


def make_grid(images: list, nrow: int = 4, padding: int = 2) -> Image.Image:
    """Arrange a list of PIL images into a grid."""
    n = len(images)
    ncol = nrow
    nrow_actual = (n + ncol - 1) // ncol

    w, h = images[0].size
    grid_w = ncol * w + (ncol + 1) * padding
    grid_h = nrow_actual * h + (nrow_actual + 1) * padding
    grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))

    for idx, img in enumerate(images):
        row = idx // ncol
        col = idx % ncol
        x = padding + col * (w + padding)
        y = padding + row * (h + padding)
        grid.paste(img, (x, y))

    return grid


def main():
    parser = argparse.ArgumentParser(description="Generate images with DDPM")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="cosine")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--output", type=str, default="outputs/samples")
    parser.add_argument("--save-intermediates", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    schedule = cosine_schedule(args.timesteps) if args.schedule == "cosine" else linear_schedule(args.timesteps)
    model = UNet(in_channels=3, base_channels=args.base_channels, channel_mults=(1, 2, 4), time_dim=256).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    ddpm = DDPM(model, schedule, device)

    print(f"Generating {args.num_images} images...")
    shape = (args.num_images, 3, args.img_size, args.img_size)

    if args.save_intermediates:
        samples, intermediates = ddpm.sample(shape, return_intermediates=True)
    else:
        samples = ddpm.sample(shape)

    # Save individual images
    os.makedirs(args.output, exist_ok=True)
    pil_images = []
    for i in range(args.num_images):
        img = tensor_to_pil(samples[i])
        img.save(f"{args.output}/sample_{i:03d}.png")
        pil_images.append(img)

    # Save grid
    nrow = min(4, args.num_images)
    grid = make_grid(pil_images, nrow=nrow)
    grid.save(f"{args.output}/grid.png")
    print(f"Saved {args.num_images} images and grid to {args.output}")

    # Save intermediates
    if args.save_intermediates and intermediates:
        inter_dir = f"{args.output}/intermediates"
        os.makedirs(inter_dir, exist_ok=True)
        for step_idx, step_samples in enumerate(intermediates):
            img = tensor_to_pil(step_samples[0])
            img.save(f"{inter_dir}/step_{step_idx:03d}.png")
        print(f"Saved {len(intermediates)} intermediate steps")


if __name__ == "__main__":
    main()
