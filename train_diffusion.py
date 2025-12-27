from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from torchvision.utils import save_image

from utils.cifar10 import get_cifar10_loaders, denorm_to_01
from utils.diffusion import UNet, Diffusion, DiffusionConfig


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ddpm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """
    100 warmup steps, then cosine decay to 0.
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, diffusion: Diffusion, loader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        loss = diffusion.training_loss(model, x)
        bs = x.shape[0]
        total += loss.item() * bs
        n += bs
    return total / max(1, n)


def save_checkpoint(
    out_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    cfg: Dict,
) -> None:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "cfg": cfg,
    }
    torch.save(payload, ckpt_dir / f"step_{step:07d}.pt")
    torch.save(payload, ckpt_dir / "last.pt")


def save_samples(
    out_dir: Path,
    step: int,
    model: torch.nn.Module,
    diffusion: Diffusion,
    device: torch.device,
    num_samples: int = 64,
    seed: Optional[int] = 0,
) -> None:
    samp_dir = out_dir / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)
    x = diffusion.sample(model, (num_samples, 3, 32, 32), clip_xhat=True, seed=seed)
    x01 = denorm_to_01(x)
    save_image(x01, samp_dir / f"step_{step:07d}.png", nrow=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, required=True)

    # training hyperparams
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # diffusion
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    parser.add_argument("--cosine_s", type=float, default=0.008)

    # unet
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--blocks_per_dim", type=int, default=2)

    # logging/saving
    parser.add_argument("--save_every_steps", type=int, default=2000)
    parser.add_argument("--eval_every_epochs", type=int, default=1)
    parser.add_argument("--sample_every_steps", type=int, default=5000)
    parser.add_argument("--num_sample_images", type=int, default=64)

    # device
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir)

    set_seed(args.seed)
    device = torch.device(args.device)

    # save args
    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    loaders = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )

    model = UNet(
        in_channels=3,
        hidden_dims=tuple(args.hidden_dims),
        blocks_per_dim=args.blocks_per_dim,
    ).to(device)

    dcfg = DiffusionConfig(
        timesteps=args.timesteps,
        schedule=args.schedule,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        cosine_s=args.cosine_s,
    )
    diffusion = Diffusion(dcfg, device=device)

    n_params = count_parameters(model)
    logger.info(f"Model parameters: {n_params:,}")

    # variance summary
    betas = diffusion.betas.detach().cpu()
    post_var = diffusion.posterior_variance.detach().cpu()
    logger.info(
        f"Forward variance beta_t: min={betas.min().item():.6g}, max={betas.max().item():.6g} (T={args.timesteps})"
    )
    logger.info(
        f"Backward posterior variance tilde_beta_t: min={post_var.min().item():.6g}, max={post_var.max().item():.6g}"
    )

    optimizer = Adam(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(loaders.train)
    scheduler = make_warmup_cosine_scheduler(optimizer, args.warmup_steps, total_steps)

    # CSV logs
    train_csv = out_dir / "train_steps.csv"
    eval_csv = out_dir / "eval_epochs.csv"

    if not train_csv.exists():
        with open(train_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["global_step", "epoch", "step_in_epoch", "lr", "train_loss"])

    if not eval_csv.exists():
        with open(eval_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "global_step", "test_loss"])

    global_step = 0
    logger.info(f"Start training: epochs={args.epochs}, steps/epoch={len(loaders.train)}, total_steps={total_steps}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(loaders.train, desc=f"Epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        for step_in_epoch, (x, _) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.training_loss(model, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            lr = scheduler.get_last_lr()[0]
            global_step += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.3e}")

            with open(train_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([global_step, epoch, step_in_epoch, lr, loss.item()])

            if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0):
                save_checkpoint(out_dir, global_step, model, optimizer, scheduler, cfg=vars(args))
                logger.info(f"Saved checkpoint at step {global_step}")

            if args.sample_every_steps > 0 and (global_step % args.sample_every_steps == 0):
                save_samples(
                    out_dir,
                    global_step,
                    model,
                    diffusion,
                    device,
                    num_samples=args.num_sample_images,
                    seed=args.seed,
                )
                logger.info(f"Saved samples at step {global_step}")

        if args.eval_every_epochs > 0 and (epoch % args.eval_every_epochs == 0):
            test_loss = evaluate_loss(model, diffusion, loaders.test, device)
            logger.info(f"[Eval] epoch={epoch} step={global_step} test_loss={test_loss:.6f}")
            with open(eval_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([epoch, global_step, test_loss])

    save_checkpoint(out_dir, global_step, model, optimizer, scheduler, cfg=vars(args))

    # final samples
    save_samples(out_dir, global_step, model, diffusion, device, num_samples=args.num_sample_images, seed=args.seed)
    logger.info("Training done.")


if __name__ == "__main__":
    main()
