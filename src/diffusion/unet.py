"""U-Net backbone for the diffusion model.

Simplified U-Net with time embedding, residual blocks, and self-attention
at lower resolutions.
"""

import torch
import torch.nn as nn
import math


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Timestep tensor [batch].
        Returns:
            Embedding [batch, dim].
        """
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    """Residual block with time conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.conv2(h)
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Self-attention block for spatial features."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.reshape(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + h


class UNet(nn.Module):
    """U-Net for noise prediction in DDPM.

    Architecture: encoder (downsampling) → bottleneck → decoder (upsampling)
    with skip connections and time conditioning at every block.

    Args:
        in_channels: Input image channels.
        base_channels: Base channel count (doubled at each level).
        channel_mults: Channel multipliers per level.
        time_dim: Timestep embedding dimension.
        num_res_blocks: Residual blocks per level.
        attention_levels: Which levels get self-attention (0-indexed).
        dropout: Dropout rate.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4),
        time_dim: int = 256,
        num_res_blocks: int = 2,
        attention_levels: tuple = (2,),
        dropout: float = 0.1,
    ):
        super().__init__()

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Initial convolution
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Encoder (downsampling)
        self.encoder_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        channels = [base_channels]
        ch = base_channels

        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                block = ResidualBlock(ch, out_ch, time_dim, dropout)
                self.encoder_blocks.append(block)
                if level in attention_levels:
                    self.encoder_blocks.append(SelfAttention(out_ch))
                ch = out_ch
                channels.append(ch)

            if level < len(channel_mults) - 1:
                self.downsample.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                channels.append(ch)

        # Bottleneck
        self.bottleneck = nn.ModuleList([
            ResidualBlock(ch, ch, time_dim, dropout),
            SelfAttention(ch),
            ResidualBlock(ch, ch, time_dim, dropout),
        ])

        # Decoder (upsampling)
        self.decoder_blocks = nn.ModuleList()
        self.upsample = nn.ModuleList()

        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                skip_ch = channels.pop()
                block = ResidualBlock(ch + skip_ch, out_ch, time_dim, dropout)
                self.decoder_blocks.append(block)
                if level in attention_levels:
                    self.decoder_blocks.append(SelfAttention(out_ch))
                ch = out_ch

            if level > 0:
                self.upsample.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))

        # Output
        self.final = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Noisy image [batch, channels, height, width].
            t: Timestep [batch].

        Returns:
            Predicted noise [batch, channels, height, width].
        """
        t_emb = self.time_embed(t)
        h = self.init_conv(x)

        # Encoder
        skips = [h]
        block_idx = 0
        down_idx = 0

        for module in self.encoder_blocks:
            if isinstance(module, ResidualBlock):
                h = module(h, t_emb)
            elif isinstance(module, SelfAttention):
                h = module(h)
            skips.append(h)

        for ds in self.downsample:
            h = ds(h)
            skips.append(h)

        # Bottleneck
        for module in self.bottleneck:
            if isinstance(module, ResidualBlock):
                h = module(h, t_emb)
            elif isinstance(module, SelfAttention):
                h = module(h)

        # Decoder
        up_idx = 0
        for module in self.decoder_blocks:
            if isinstance(module, ResidualBlock):
                skip = skips.pop() if skips else torch.zeros_like(h)
                h = torch.cat([h, skip], dim=1)
                h = module(h, t_emb)
            elif isinstance(module, SelfAttention):
                h = module(h)

        for us in self.upsample:
            h = us(h)

        return self.final(h)
