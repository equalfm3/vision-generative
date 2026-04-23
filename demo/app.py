"""Gradio demo for image generation with the trained DDPM model."""

import torch
import numpy as np
import argparse

from src.diffusion.unet import UNet
from src.diffusion.ddpm import DDPM
from src.diffusion.scheduler import cosine_schedule
from src.diffusion.sample import tensor_to_pil, make_grid


def create_demo(checkpoint_path: str, device: str = "cpu"):
    """Create a Gradio interface for image generation."""
    import gradio as gr

    schedule = cosine_schedule(1000)
    model = UNet(in_channels=3, base_channels=64, channel_mults=(1, 2, 4), time_dim=256)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    ddpm = DDPM(model, schedule, torch.device(device))

    def generate(num_images: int, seed: int):
        torch.manual_seed(seed)
        shape = (int(num_images), 3, 32, 32)
        samples = ddpm.sample(shape)
        images = [tensor_to_pil(samples[i]) for i in range(int(num_images))]
        grid = make_grid(images, nrow=min(4, int(num_images)))
        return grid

    demo = gr.Interface(
        fn=generate,
        inputs=[
            gr.Slider(1, 16, value=4, step=1, label="Number of images"),
            gr.Number(value=42, label="Random seed"),
        ],
        outputs=gr.Image(type="pil", label="Generated images"),
        title="DDPM Image Generator",
        description="Generate images using a trained Denoising Diffusion Probabilistic Model.",
    )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    demo = create_demo(args.checkpoint, args.device)
    demo.launch()
