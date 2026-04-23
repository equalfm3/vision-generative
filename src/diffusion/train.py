"""Training loop for the DDPM diffusion model."""

import argparse
import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.diffusion.unet import UNet
from src.diffusion.ddpm import DDPM
from src.diffusion.scheduler import linear_schedule, cosine_schedule


def get_dataset(name: str = "cifar10", img_size: int = 32):
    """Get training dataset with normalization to [-1, 1]."""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # Scale to [-1, 1]
    ])

    if name == "cifar10":
        dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    elif name == "mnist":
        transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # 1ch -> 3ch
            transforms.Normalize([0.5], [0.5]),
        ])
        dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Train DDPM")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--output", type=str, default="outputs/ddpm")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Noise schedule
    if args.schedule == "cosine":
        schedule = cosine_schedule(args.timesteps)
    else:
        schedule = linear_schedule(args.timesteps)

    # Model
    model = UNet(
        in_channels=3,
        base_channels=args.base_channels,
        channel_mults=(1, 2, 4),
        time_dim=256,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"U-Net parameters: {total_params / 1e6:.2f}M")

    ddpm = DDPM(model, schedule, device)

    # Data
    dataset = get_dataset(args.dataset)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Training
    os.makedirs(args.output, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch}")
        for images, _ in pbar:
            images = images.to(device)
            loss = ddpm.compute_loss(images)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}: avg_loss={avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f"{args.output}/best.pt")

        # Save periodic checkpoint
        if epoch % 10 == 0:
            torch.save(model.state_dict(), f"{args.output}/epoch_{epoch}.pt")

    print(f"Training complete. Best loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
