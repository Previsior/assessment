from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torchvision.utils import save_image
from omegaconf import OmegaConf

from utils.diffusion import UNet, Diffusion, DiffusionConfig
from utils.igpt import IGPT, IGPTConfig, vqgan_decode_from_indices
from taming.models.vqgan import VQModel


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_ckpt(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Unexpected checkpoint format: {type(ckpt)}")


def _get_args_from_ckpt(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    # diffusion script used "cfg"; igpt script used "args"
    if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
        return ckpt["cfg"]
    if "args" in ckpt and isinstance(ckpt["args"], dict):
        return ckpt["args"]
    return {}


def _ensure_out_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def _maybe_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _save_batch_images(x01: torch.Tensor, out_dir: Path, start_idx: int) -> int:
    """
    x01: [B,3,H,W] in [0,1]
    returns next index
    """
    b = x01.shape[0]
    for i in range(b):
        fname = out_dir / f"{start_idx + i:06d}.png"
        save_image(x01[i], fname)
    return start_idx + b


def _print_timing(prefix: str, n: int, gen_s: float, io_s: float) -> None:
    total = gen_s + io_s
    ips_gen = (n / gen_s) if gen_s > 0 else float("inf")
    ips_total = (n / total) if total > 0 else float("inf")
    ms_gen = (gen_s * 1000.0 / n) if n > 0 else 0.0
    ms_total = (total * 1000.0 / n) if n > 0 else 0.0
    print(f"[{prefix}] images={n}")
    print(f"[{prefix}] gen_time={gen_s:.3f}s ({ips_gen:.2f} img/s, {ms_gen:.2f} ms/img)")
    print(f"[{prefix}] io_time ={io_s:.3f}s")
    print(f"[{prefix}] total   ={total:.3f}s ({ips_total:.2f} img/s, {ms_total:.2f} ms/img)")


# Diffusion eval (UNet-DDPM)
def build_diffusion_from_ckpt(ckpt: Dict[str, Any], device: torch.device):
    args = _get_args_from_ckpt(ckpt)
    hidden_dims = tuple(args.get("hidden_dims", [64, 128, 256, 512]))
    blocks_per_dim = int(args.get("blocks_per_dim", 2))

    model = UNet(
        in_channels=3,
        hidden_dims=hidden_dims,
        blocks_per_dim=blocks_per_dim,
    ).to(device)

    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()

    dcfg = DiffusionConfig(
        timesteps=int(args.get("timesteps", 1000)),
        schedule=str(args.get("schedule", "cosine")),
        beta_start=float(args.get("beta_start", 1e-4)),
        beta_end=float(args.get("beta_end", 2e-2)),
        cosine_s=float(args.get("cosine_s", 0.008)),
    )
    diffusion = Diffusion(dcfg, device=device)
    return model, diffusion


@torch.no_grad()
def sample_diffusion(
    ckpt_path: str,
    out_dir: Path,
    num_images: int,
    batch_size: int,
    device: torch.device,
    seed: int = 0,
    clip_xhat: bool = True,
    include_io_in_time: bool = False,
    warmup: bool = True,
) -> Dict[str, float]:
    ckpt = _load_ckpt(ckpt_path, map_location="cpu")
    model, diffusion = build_diffusion_from_ckpt(ckpt, device)

    _ensure_out_dir(out_dir)
    set_seed(seed)

    # warmup (helps stabilize timing on GPU)
    if warmup and num_images > 0:
        b = min(batch_size, num_images)
        _maybe_sync(device)
        _ = diffusion.sample(model, (b, 3, 32, 32), clip_xhat=clip_xhat, seed=None)
        _maybe_sync(device)

    saved = 0
    idx = 0
    gen_time = 0.0
    io_time = 0.0

    while saved < num_images:
        b = min(batch_size, num_images - saved)

        # generation timing (excluding saving)
        _maybe_sync(device)
        t0 = time.perf_counter()
        x = diffusion.sample(model, (b, 3, 32, 32), clip_xhat=clip_xhat, seed=None)
        x01 = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        _maybe_sync(device)
        t1 = time.perf_counter()
        gen_time += (t1 - t0)

        # saving timing
        t2 = time.perf_counter()
        idx = _save_batch_images(x01, out_dir, idx)
        t3 = time.perf_counter()
        io_time += (t3 - t2)

        saved += b

    # optionally fold IO into "gen_time" if user wants
    if include_io_in_time:
        gen_time = gen_time + io_time
        io_time = 0.0

    _print_timing("diffusion", saved, gen_time, io_time)
    return {"gen_time_s": gen_time, "io_time_s": io_time, "num_images": float(saved)}


# iGPT eval (VQGAN + Causal Transformer)
def load_vqgan(vqgan_config: str, vqgan_ckpt: str, device: torch.device) -> Tuple[Any, int]:
    cfg = OmegaConf.load(vqgan_config)
    params = cfg["model"]["params"]
    vqgan = VQModel(**params, ckpt_path=vqgan_ckpt).to(device)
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


def build_igpt_from_ckpt(ckpt: Dict[str, Any], device: torch.device, vocab_size: int):
    args = _get_args_from_ckpt(ckpt)
    d_model = int(args.get("d_model", 512))
    n_heads = int(args.get("n_heads", 8))
    n_layers = int(args.get("n_layers", 8))
    dropout = float(args.get("dropout", 0.1))

    cfg = IGPTConfig(
        vocab_size=vocab_size,
        max_seq_len=65,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    )
    model = IGPT(cfg).to(device)

    state = ckpt.get("model", ckpt)
    if isinstance(state, dict) and len(state) > 0 and all(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def sample_igpt(
    ckpt_path: str,
    vqgan_config: str,
    vqgan_ckpt: str,
    out_dir: Path,
    num_images: int,
    batch_size: int,
    device: torch.device,
    seed: int = 0,
    temperature: float = 1.0,
    top_k: int = 0,
    include_io_in_time: bool = False,
    warmup: bool = True,
) -> Dict[str, float]:
    ckpt = _load_ckpt(ckpt_path, map_location="cpu")
    vqgan, codebook_size = load_vqgan(vqgan_config, vqgan_ckpt, device)
    bos_id = codebook_size
    vocab_size = codebook_size + 1

    model = build_igpt_from_ckpt(ckpt, device, vocab_size=vocab_size)

    _ensure_out_dir(out_dir)
    set_seed(seed)

    # warmup
    if warmup and num_images > 0:
        b = min(batch_size, num_images)
        _maybe_sync(device)
        toks = model.generate(
            bos_id=bos_id, steps=64, temperature=temperature, top_k=top_k,
            device=device, batch_size=b
        ).clamp(0, codebook_size - 1)
        idx_bhw = toks.view(b, 8, 8)
        _ = vqgan_decode_from_indices(vqgan, idx_bhw)
        _maybe_sync(device)

    saved = 0
    idx = 0
    gen_time = 0.0
    decode_time = 0.0
    io_time = 0.0

    while saved < num_images:
        b = min(batch_size, num_images - saved)

        # ---- token sampling time ----
        _maybe_sync(device)
        t0 = time.perf_counter()
        tokens = model.generate(
            bos_id=bos_id,
            steps=64,
            temperature=temperature,
            top_k=top_k,
            device=device,
            batch_size=b,
        ).clamp(0, codebook_size - 1)
        _maybe_sync(device)
        t1 = time.perf_counter()
        gen_time += (t1 - t0)

        # ---- VQ decode time ----
        idx_bhw = tokens.view(b, 8, 8)
        _maybe_sync(device)
        t2 = time.perf_counter()
        x = vqgan_decode_from_indices(vqgan, idx_bhw)  # [-1,1]
        x01 = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        _maybe_sync(device)
        t3 = time.perf_counter()
        decode_time += (t3 - t2)

        # ---- saving time ----
        t4 = time.perf_counter()
        idx = _save_batch_images(x01, out_dir, idx)
        t5 = time.perf_counter()
        io_time += (t5 - t4)

        saved += b

    # merge timing if requested
    if include_io_in_time:
        gen_time = gen_time + decode_time + io_time
        decode_time = 0.0
        io_time = 0.0

    # print breakdown
    total_gen = gen_time + decode_time
    _print_timing("igpt(gen+decode)", saved, total_gen, io_time)
    # also print split
    if not include_io_in_time:
        print(f"[igpt] token_gen_time={gen_time:.3f}s, decode_time={decode_time:.3f}s")

    return {
        "token_gen_time_s": gen_time,
        "decode_time_s": decode_time,
        "io_time_s": io_time,
        "num_images": float(saved),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["diffusion", "igpt"])
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint (last.pt or step_*.pt)")
    parser.add_argument("--out_dir", type=str, required=True, help="Output folder to save PNG images")
    parser.add_argument("--num_images", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)

    # timing options
    parser.add_argument("--warmup", action="store_true", help="Run one warmup batch before timing")
    parser.add_argument("--include_io_in_time", action="store_true", help="Include PNG writing time in 'gen_time'")
    parser.add_argument("--save_timing_json", action="store_true", help="Save timing summary to out_dir/timing.json")

    # diffusion options
    parser.add_argument("--clip_xhat", action="store_true", help="Clip x0_hat to [-1,1] each step (DDPM)")

    # igpt options
    parser.add_argument("--vqgan_config", type=str, default=None, help="YAML used to train the VQGAN")
    parser.add_argument("--vqgan_ckpt", type=str, default="cifar10_vqgan_f4.ckpt")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)

    args = parser.parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    _ensure_out_dir(out_dir)

    set_seed(args.seed)

    if args.mode == "diffusion":
        timing = sample_diffusion(
            ckpt_path=args.ckpt,
            out_dir=out_dir,
            num_images=args.num_images,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
            clip_xhat=bool(args.clip_xhat),
            include_io_in_time=bool(args.include_io_in_time),
            warmup=bool(args.warmup),
        )
    else:
        if args.vqgan_config is None:
            raise ValueError("--vqgan_config is required for --mode igpt")
        timing = sample_igpt(
            ckpt_path=args.ckpt,
            vqgan_config=args.vqgan_config,
            vqgan_ckpt=args.vqgan_ckpt,
            out_dir=out_dir,
            num_images=args.num_images,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            include_io_in_time=bool(args.include_io_in_time),
            warmup=bool(args.warmup),
        )

    if args.save_timing_json:
        import json
        payload = {
            "mode": args.mode,
            "ckpt": args.ckpt,
            "num_images": args.num_images,
            "batch_size": args.batch_size,
            "device": str(device),
            "warmup": bool(args.warmup),
            "include_io_in_time": bool(args.include_io_in_time),
            "timing": timing,
        }
        with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[timing] saved to {out_dir / 'timing.json'}")


if __name__ == "__main__":
    main()
