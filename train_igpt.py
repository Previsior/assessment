# train_igpt.py
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from omegaconf import OmegaConf

from taming.models.vqgan import VQModel
from utils.igpt import IGPT, IGPTConfig, count_parameters, vqgan_encode_to_indices, vqgan_decode_from_indices


def set_seed(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_warmup_cosine_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()
    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def get_cifar10_loaders(data_dir: str, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
    tf_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # -> [-1,1]
    ])
    tf_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=tf_train)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tf_test)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin, drop_last=False)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: IGPT, vqgan: VQModel, loader: DataLoader, device: torch.device, bos_id: int) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for x, _ in loader:
        x = x.to(device, non_blocking=True)

        idx_bhw = vqgan_encode_to_indices(vqgan, x)
        tokens = idx_bhw.view(idx_bhw.size(0), -1)

        inp = torch.cat([torch.full((tokens.size(0), 1), bos_id, device=device, dtype=torch.long),
                         tokens[:, :-1]], dim=1)
        tgt = tokens

        logits = model(inp)  # [B,64,V]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")

        total_loss += loss.item()
        total_tokens += tgt.numel()

    return total_loss / max(1, total_tokens)


def save_checkpoint(out_dir: Path, step: int, model: IGPT, optimizer, scheduler, args_dict: dict) -> None:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "args": args_dict,
    }
    torch.save(payload, ckpt_dir / f"step_{step:07d}.pt")
    torch.save(payload, ckpt_dir / "last.pt")


@torch.no_grad()
def save_samples(out_dir: Path, step: int, model: IGPT, vqgan: VQModel,
                 device: torch.device, bos_id: int, codebook_size: int,
                 num_samples: int = 64, seed: int = 0,
                 temperature: float = 1.0, top_k: int = 0) -> None:
    samp_dir = out_dir / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)

    tokens = model.generate(
        bos_id=bos_id,
        steps=64,
        temperature=temperature,
        top_k=top_k,
        device=device,
        batch_size=num_samples,
    )

    tokens = tokens.clamp(0, codebook_size - 1)
    idx_bhw = tokens.view(num_samples, 8, 8)

    x_rec = vqgan_decode_from_indices(vqgan, idx_bhw)  # [-1,1]
    x01 = ((x_rec + 1.0) * 0.5).clamp(0, 1)
    save_image(x01, samp_dir / f"step_{step:07d}.png", nrow=8)


def load_vqgan_from_config(cfg_path: str, ckpt_path: str, device: torch.device) -> Tuple[VQModel, int]:
    cfg = OmegaConf.load(cfg_path)
    model_cfg = cfg["model"]
    params = model_cfg["params"]
    vqgan = VQModel(**params, ckpt_path=ckpt_path).to(device)
    vqgan.eval()
    for p in vqgan.parameters():
        p.requires_grad_(False)

    codebook_size = None
    q = getattr(vqgan, "quantize", None)
    for attr in ("n_e", "n_embed", "num_embeddings", "vocab_size"):
        if q is not None and hasattr(q, attr):
            codebook_size = int(getattr(q, attr))
            break
    if codebook_size is None:
        codebook_size = int(params.get("n_embed"))
    return vqgan, codebook_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, required=True)

    # VQGAN
    parser.add_argument("--vqgan_config", type=str, required=True)
    parser.add_argument("--vqgan_ckpt", type=str, default="cifar10_vqgan_f4.ckpt")

    # model arch
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.15)

    # train hyperparams
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")

    # logging / saving
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--eval_every_epochs", type=int, default=1)
    parser.add_argument("--sample_every", type=int, default=5000)
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--sample_temp", type=float, default=1.0)
    parser.add_argument("--sample_top_k", type=int, default=0)

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    (out_dir / "samples").mkdir(exist_ok=True)

    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    set_seed(args.seed)
    device = torch.device(args.device)

    # load VQGAN (frozen)
    vqgan, codebook_size = load_vqgan_from_config(args.vqgan_config, args.vqgan_ckpt, device)
    bos_id = codebook_size
    vocab_size = codebook_size + 1

    # iGPT
    cfg = IGPTConfig(
        vocab_size=vocab_size,
        max_seq_len=65,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    model = IGPT(cfg).to(device)

    n_params = count_parameters(model, trainable_only=True)
    print(f"[iGPT] vocab_size={vocab_size} (codebook={codebook_size}, bos_id={bos_id}), seq_len=65")
    print(f"[iGPT] params(trainable) = {n_params:,}")

    train_loader, test_loader = get_cifar10_loaders(args.data_dir, args.batch_size, args.num_workers)

    optimizer = AdamW(model.parameters(), lr=args.lr, betas=tuple(args.betas), weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = make_warmup_cosine_scheduler(optimizer, args.warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

    train_csv = out_dir / "train_steps.csv"
    eval_csv = out_dir / "eval_epochs.csv"
    if not train_csv.exists():
        with open(train_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["global_step", "epoch", "step_in_epoch", "lr", "train_loss"])
    if not eval_csv.exists():
        with open(eval_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "global_step", "test_nll"])

    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        for step_in_epoch, (x, _) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)

            with torch.no_grad():
                idx_bhw = vqgan_encode_to_indices(vqgan, x)  # [B,8,8]
                tokens = idx_bhw.view(idx_bhw.size(0), -1)  # [B,64]

            inp = torch.cat([torch.full((tokens.size(0), 1), bos_id, device=device, dtype=torch.long),
                             tokens[:, :-1]], dim=1)
            tgt = tokens

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(inp)  # [B,64,V]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="mean")

            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            lr = scheduler.get_last_lr()[0]
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

            if global_step % args.log_every == 0:
                with open(train_csv, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([global_step, epoch, step_in_epoch, lr, loss.item()])

            if args.save_every > 0 and (global_step % args.save_every == 0):
                save_checkpoint(out_dir, global_step, model, optimizer, scheduler, vars(args))
                print(f"[ckpt] saved at step {global_step}")

            if args.sample_every > 0 and (global_step % args.sample_every == 0):
                save_samples(out_dir, global_step, model, vqgan, device, bos_id, codebook_size,
                             num_samples=args.num_samples, seed=args.seed,
                             temperature=args.sample_temp, top_k=args.sample_top_k)
                print(f"[sample] saved at step {global_step}")

        if args.eval_every_epochs > 0 and (epoch % args.eval_every_epochs == 0):
            test_nll = evaluate(model, vqgan, test_loader, device, bos_id)
            print(f"[eval] epoch={epoch} step={global_step} test_nll={test_nll:.4f}")
            with open(eval_csv, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, global_step, test_nll])

    save_checkpoint(out_dir, global_step, model, optimizer, scheduler, vars(args))

    save_samples(out_dir, global_step, model, vqgan, device, bos_id, codebook_size,
                 num_samples=args.num_samples, seed=args.seed,
                 temperature=args.sample_temp, top_k=args.sample_top_k)
    print("Done.")


if __name__ == "__main__":
    main()
