"""Unified paired-batch trainer strictly isolated to train split with val calibration."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from stegoguard.models.baseline_srnet import SRNet
from stegoguard.stage2_detector import DualStreamStegoNet


class PairedStegoDataset(Dataset):
    """Loads strictly train/val paired cover and stego images."""

    def __init__(self, manifest_csv: Path, split: str = "train") -> None:
        rows_by_cover: dict[str, dict[str, list[str]]] = {}
        with open(manifest_csv) as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    cid = row["cover_id"]
                    if cid not in rows_by_cover:
                        rows_by_cover[cid] = {"cover": [], "stego": []}
                    bucket = "cover" if row["label"] == "0" else "stego"
                    rows_by_cover[cid][bucket].append(row["path"])

        self.pairs: list[tuple[str, str]] = [
            (c, s) for grp in rows_by_cover.values() for c in grp["cover"] for s in grp["stego"]
        ]
        self.to_tensor = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        c_path, s_path = self.pairs[idx]
        with Image.open(c_path) as c_img, Image.open(s_path) as s_img:
            t_c = self.to_tensor(c_img.convert("RGB"))
            t_s = self.to_tensor(s_img.convert("RGB"))

        if torch.rand(1).item() > 0.5:
            t_c, t_s = torch.flip(t_c, dims=[-1]), torch.flip(t_s, dims=[-1])
        if torch.rand(1).item() > 0.5:
            t_c, t_s = torch.flip(t_c, dims=[-2]), torch.flip(t_s, dims=[-2])
        return t_c, t_s


def _train_epochs(
    model: nn.Module, loader: DataLoader, epochs: int, lr: float, device: torch.device, desc: str
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        tot_loss = 0.0
        for t_c, t_s in loader:
            b = t_c.size(0)
            x = torch.cat([t_c, t_s], dim=0).to(device)
            y = torch.cat([torch.zeros(b, dtype=torch.long), torch.ones(b, dtype=torch.long)], dim=0).to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
        print(f"[{desc}] Epoch [{ep + 1}/{epochs}] Loss: {tot_loss / max(1, len(loader)):.4f}")


def _calibrate_val(model: nn.Module, val_csv: Path, device: torch.device) -> tuple[float, float]:
    model.eval()
    val_loader = DataLoader(PairedStegoDataset(val_csv, split="val"), batch_size=16)
    c_logits, s_logits = [], []
    with torch.no_grad():
        for t_c, t_s in val_loader:
            c_logits.append(model(t_c.to(device)))
            s_logits.append(model(t_s.to(device)))
    if not c_logits:
        return 1.2, -0.5
    cat_c, cat_s = torch.cat(c_logits, dim=0), torch.cat(s_logits, dim=0)
    all_logits = torch.cat([cat_c, cat_s], dim=0)
    all_y = torch.cat([torch.zeros(len(cat_c)), torch.ones(len(cat_s))], dim=0).long().to(device)

    best_t, best_loss = 1.0, float("inf")
    crit = nn.CrossEntropyLoss()
    for t_cand in np.linspace(0.6, 2.5, 39):
        l_val = crit(all_logits / t_cand, all_y).item()
        if l_val < best_loss:
            best_loss, best_t = l_val, float(t_cand)

    energies = (-best_t * torch.logsumexp(cat_c / best_t, dim=-1)).cpu().numpy()
    ood_thresh = float(np.percentile(energies, 95))
    return best_t, ood_thresh


def train_pipeline(
    train_csv: Path,
    val_csv: Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    ckpt_dir: Path = Path("checkpoints"),
) -> None:
    """Trains Baseline SRNet and StegoGuard-AW on train split and calibrates on val split."""
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev)
    print(f"Training on device: {device} | Train: {train_csv} | Val: {val_csv}")
    ckpt_dir.mkdir(exist_ok=True)
    loader = DataLoader(PairedStegoDataset(train_csv, split="train"), batch_size=batch_size, shuffle=True)

    # 1. Train Baseline SRNet
    baseline = SRNet().to(device)
    _train_epochs(baseline, loader, epochs=epochs, lr=lr, device=device, desc="SRNet")
    torch.save(baseline.state_dict(), ckpt_dir / "baseline_srnet.pt")
    print(f"Saved baseline SRNet to {ckpt_dir / 'baseline_srnet.pt'}")

    # 2. Train StegoGuard DualStream
    stegoguard = DualStreamStegoNet().to(device)
    _train_epochs(stegoguard, loader, epochs=epochs, lr=lr, device=device, desc="StegoGuard-AW")
    t_cal, ood_cal = _calibrate_val(stegoguard, val_csv, device)
    print(f"Calibrated StegoGuard: Temperature={t_cal:.3f}, OOD Threshold={ood_cal:.3f}")

    ckpt_stego = ckpt_dir / "stegoguard_stage2.pt"
    torch.save({"model": stegoguard.state_dict(), "temperature": t_cal, "ood_threshold": ood_cal}, ckpt_stego)
    print(f"Saved StegoGuard-AW checkpoint to {ckpt_stego}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, default=Path("data/real/train_manifest.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/real/val_manifest.csv"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    train_pipeline(args.train_manifest, args.val_manifest, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
