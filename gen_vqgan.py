import os
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from taming.models.vqgan import VQModel


@torch.no_grad()
def main():
    data_dir = "./data"
    vqgan_config = "configs/cifar10_vqgan_f4.yaml"
    vqgan_ckpt = "/workspace/assessment/logs/2025-12-26T03-28-21_cifar10_vqgan_f4/checkpoints/last.ckpt"
    out_dir = Path("./output/gen_vqgan_train")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # CIFAR10 val/test: 1万张
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),  # -> [-1,1]
    ])
    ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=tf) # train
    # ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tf) # val
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=8, pin_memory=True)

    # load VQGAN
    cfg = OmegaConf.load(vqgan_config)
    params = cfg["model"]["params"]
    vqgan = VQModel(**params, ckpt_path=vqgan_ckpt).to(device).eval()

    # 导出重建图像
    idx = 0
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        # forward 重建：decode(quantize(encode(x)))
        xrec, _ = vqgan(x)  # vqgan.forward returns (dec, diff)
        xrec = ((xrec + 1.0) * 0.5).clamp(0, 1)  # -> [0,1] for saving

        for b in range(xrec.size(0)):
            save_image(xrec[b], out_dir / f"{idx:05d}.png")
            idx += 1

    print("saved:", idx, "images to", str(out_dir))


if __name__ == "__main__":
    main()
