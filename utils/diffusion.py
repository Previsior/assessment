from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """
    timesteps: (B,) int/long
    return: (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _pick_group_norm_groups(num_channels: int, max_groups: int = 8) -> int:
    """
    伪代码固定 num_groups=8。这里做个小鲁棒：如果不能整除，就找 <=8 的最大因子。
    """
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, temb_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(_pick_group_norm_groups(out_channels, 8), out_channels)
        self.temb_proj = nn.Linear(temb_channels, out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(_pick_group_norm_groups(out_channels, 8), out_channels)

        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        # h = Conv -> GN -> SiLU
        h = self.conv1(x)
        h = self.gn1(h)
        h = F.silu(h)

        # add temb
        temb_out = self.temb_proj(temb)  # (B, out_channels)
        h = h + temb_out[:, :, None, None]

        # h = Conv -> GN -> SiLU
        h = self.conv2(h)
        h = self.gn2(h)
        h = F.silu(h)

        return self.skip(x) + h


class Downsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    """
    尽量贴合你给的伪代码结构（DDPM style）。
    """
    def __init__(
        self,
        in_channels: int = 3,
        hidden_dims: Tuple[int, ...] = (64, 128, 256, 512),
        blocks_per_dim: int = 2,
        max_period: int = 10000,
    ):
        super().__init__()
        assert len(hidden_dims) >= 1
        self.in_channels = in_channels
        self.hidden_dims = list(hidden_dims)
        self.blocks_per_dim = blocks_per_dim
        self.max_period = max_period

        base = self.hidden_dims[0]
        self.temb_channels = base * 4

        self.time_mlp = nn.Sequential(
            nn.Linear(base, self.temb_channels),
            nn.SiLU(),
            nn.Linear(self.temb_channels, self.temb_channels),
        )

        self.in_conv = nn.Conv2d(in_channels, base, 3, padding=1)

        # ---- build down path ----
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        prev_ch = base
        down_block_chans = [prev_ch]  # aligns with hs append order (initial h included)

        for i, hdim in enumerate(self.hidden_dims):
            stage = nn.ModuleList()
            for _ in range(blocks_per_dim):
                stage.append(ResidualBlock(prev_ch, hdim, self.temb_channels))
                prev_ch = hdim
                down_block_chans.append(prev_ch)
            self.down_blocks.append(stage)

            if i != len(self.hidden_dims) - 1:
                self.downsamples.append(Downsample(prev_ch))
                down_block_chans.append(prev_ch)
            else:
                self.downsamples.append(nn.Identity())  # placeholder (won't be used)

        # ---- mid ----
        self.mid1 = ResidualBlock(prev_ch, prev_ch, self.temb_channels)
        self.mid2 = ResidualBlock(prev_ch, prev_ch, self.temb_channels)

        # ---- build up path ----
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        stack = down_block_chans.copy()
        # reversed over (i, hidden_dim) where i is original index
        for i, hdim in list(enumerate(self.hidden_dims))[::-1]:
            stage = nn.ModuleList()
            for _ in range(blocks_per_dim + 1):
                dch = stack.pop()
                stage.append(ResidualBlock(prev_ch + dch, hdim, self.temb_channels))
                prev_ch = hdim
            self.up_blocks.append(stage)
            if i != 0:
                self.upsamples.append(Upsample(prev_ch))

        self.out_gn = nn.GroupNorm(_pick_group_norm_groups(prev_ch, 8), prev_ch)
        self.out_conv = nn.Conv2d(prev_ch, in_channels, 3, padding=1)

        # store for sanity
        self._down_block_chans = down_block_chans

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        t: (B,) long
        return: (B, C, H, W) predicted epsilon
        """
        emb = timestep_embedding(t, self.hidden_dims[0], max_period=self.max_period)
        emb = self.time_mlp(emb)

        h = self.in_conv(x)
        hs = [h]  # keep activations for skip connections

        # down path
        for i, stage in enumerate(self.down_blocks):
            for block in stage:
                h = block(h, emb)
                hs.append(h)
            if i != len(self.down_blocks) - 1:
                h = self.downsamples[i](h)
                hs.append(h)

        # mid
        h = self.mid1(h, emb)
        h = self.mid2(h, emb)

        # up path
        down_block_chans = self._down_block_chans.copy()
        # self.up_blocks are already in reversed order of hidden_dims
        for stage_idx, stage in enumerate(self.up_blocks):
            # original i = len(hidden_dims)-1 - stage_idx
            original_i = (len(self.hidden_dims) - 1) - stage_idx
            for j, block in enumerate(stage):
                dch = down_block_chans.pop()
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = block(h, emb)
                # in pseudocode upsample happens when (i and j==blocks_per_dim)
                if original_i != 0 and j == self.blocks_per_dim:
                    # upsamples are stored for original_i != 0 in same order as stages except the last (original_i==0)
                    upsample_idx = stage_idx  # since stage_idx starts at original last -> 0, it matches upsamples list
                    if upsample_idx < len(self.upsamples):
                        h = self.upsamples[upsample_idx](h)

        h = self.out_gn(h)
        h = F.silu(h)
        out = self.out_conv(h)
        return out


# ---------------- Diffusion (DDPM) ----------------

def linear_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float32)


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    # Nichol & Dhariwal style cosine schedule (optional)
    steps = T + 1
    x = torch.linspace(0, T, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-4, 0.9999).float()


def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    a: (T,)
    t: (B,)
    return: (B, 1, 1, 1) broadcastable to x_shape
    """
    b = t.shape[0]
    out = a.gather(0, t).reshape(b, *((1,) * (len(x_shape) - 1)))
    return out


@dataclass
class DiffusionConfig:
    timesteps: int = 1000
    schedule: Literal["linear", "cosine"] = "linear"
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    cosine_s: float = 0.008


class Diffusion:
    """
    DDPM:
      q(x_t|x_0)=N(sqrt(alpha_bar_t)x0, (1-alpha_bar_t)I)
      model predicts epsilon
    """
    def __init__(self, cfg: DiffusionConfig, device: torch.device):
        self.cfg = cfg
        self.device = device

        if cfg.schedule == "linear":
            betas = linear_beta_schedule(cfg.timesteps, cfg.beta_start, cfg.beta_end)
        elif cfg.schedule == "cosine":
            betas = cosine_beta_schedule(cfg.timesteps, cfg.cosine_s)
        else:
            raise ValueError(f"Unknown schedule: {cfg.schedule}")

        self.betas = betas.to(device)                                # (T,)
        self.alphas = (1.0 - self.betas).to(device)                  # (T,)
        self.alpha_bars = torch.cumprod(self.alphas, dim=0).to(device)  # (T,)

        self.alpha_bars_prev = torch.cat(
            [torch.tensor([1.0], device=device), self.alpha_bars[:-1]], dim=0
        )

        # For x0 prediction
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Posterior q(x_{t-1}|x_t, x_0) variance
        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars)
        ).clamp(min=0.0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_t = sqrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * eps
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = _extract(self.sqrt_alpha_bars, t, x0.shape)
        sqrt_omab = _extract(self.sqrt_one_minus_alpha_bars, t, x0.shape)
        return sqrt_ab * x0 + sqrt_omab * noise

    def training_loss(self, model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
        b = x0.shape[0]
        t = torch.randint(0, self.cfg.timesteps, (b,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise=noise)
        eps_pred = model(xt, t)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        clip_xhat: bool = True,
    ) -> torch.Tensor:
        """
        Sample x_{t-1} from x_t.
        """
        eps = model(x, t)

        # x_hat = (x_t - sigma_t * eps) / alpha_t
        # here alpha_t = sqrt(alpha_bar_t), sigma_t = sqrt(1-alpha_bar_t)
        sqrt_ab = _extract(self.sqrt_alpha_bars, t, x.shape)
        sqrt_omab = _extract(self.sqrt_one_minus_alpha_bars, t, x.shape)
        x_hat = (x - sqrt_omab * eps) / (sqrt_ab + 1e-8)
        if clip_xhat:
            x_hat = x_hat.clamp(-1.0, 1.0)

        # posterior mean (DDPM)
        betas_t = _extract(self.betas, t, x.shape)
        alphas_t = _extract(self.alphas, t, x.shape)
        alpha_bar_t = _extract(self.alpha_bars, t, x.shape)
        alpha_bar_prev_t = _extract(self.alpha_bars_prev, t, x.shape)

        coef1 = (torch.sqrt(alpha_bar_prev_t) * betas_t) / (1.0 - alpha_bar_t + 1e-8)
        coef2 = (torch.sqrt(alphas_t) * (1.0 - alpha_bar_prev_t)) / (1.0 - alpha_bar_t + 1e-8)
        mean = coef1 * x_hat + coef2 * x

        var = _extract(self.posterior_variance, t, x.shape)

        # if t == 0: return mean (no noise)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return mean + nonzero_mask * torch.sqrt(var + 1e-8) * noise

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        clip_xhat: bool = True,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        ancestral sampling from N(0, I)
        returns x0 in [-1,1]
        """
        if seed is not None:
            g = torch.Generator(device=self.device)
            g.manual_seed(seed)
            x = torch.randn(shape, device=self.device, generator=g)
        else:
            x = torch.randn(shape, device=self.device)

        model.eval()
        for ti in reversed(range(self.cfg.timesteps)):
            t = torch.full((shape[0],), ti, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, clip_xhat=clip_xhat)
        return x
