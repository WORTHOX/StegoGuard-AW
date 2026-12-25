"""Trains M3-friendly SRM+Linear and CompactSRMNet (<200k params) on strict same-format pairs."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from stegoguard.config import DEFAULT_CONFIG
from stegoguard.models.classical import extract_srm_feature_vector
from stegoguard.models.srm_cnn import CompactSRMNet
from stegoguard.stego_utils import seed_everything

PIXEL_ATTACKS_PNG = frozenset({"lsb_rep", "lsb_match", "lsb"})
PIXEL_ATTACKS_JPG = frozenset({"jpeg_dct"})


def _load_strict_pairs(manifest_csv: Path, split: str, fmt: str, attacks: frozenset[str]) -> list[tuple[str, str]]:
    """Pairs each stego strictly with its exact (cover_id, format, qf) clean cover."""
    covers: dict[tuple[str, str, str], str] = {}
    stegos: list[tuple[str, str, str, str]] = []
    with open(manifest_csv) as f:
        for r in csv.DictReader(f):
            if r.get("split") != split:
                continue
            r_fmt = r.get("format") or ("JPEG" if r["path"].lower().endswith((".jpg", ".jpeg")) else "PNG")
            if r_fmt != fmt:
                continue
            key = (r["cover_id"], r_fmt, r["qf"])
            if r["label"] == "0":
                covers[key] = r["path"]
            elif r["attack_type"] in attacks:
                stegos.append((key[0], key[1], key[2], r["path"]))
    return [(covers[(cid, fm, qf)], sp) for cid, fm, qf, sp in stegos if (cid, fm, qf) in covers]


class StrictPairDataset(Dataset):
    """Caches uint8 tensors in RAM once (~192 KB/tile) for fast 8 GB M3 training."""

    def __init__(self, pairs: list[tuple[str, str]], cache: dict[str, np.ndarray], allow_rot90: bool = True) -> None:
        self.pairs = pairs
        self.cache = cache
        self.allow_rot90 = allow_rot90
        for c_p, s_p in pairs:
            for p in (c_p, s_p):
                if p not in cache:
                    with Image.open(p) as im:
                        cache[p] = np.array(im.convert("RGB"), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        c_p, s_p = self.pairs[idx]
        t_c = torch.from_numpy(self.cache[c_p]).permute(2, 0, 1)
        t_s = torch.from_numpy(self.cache[s_p]).permute(2, 0, 1)
        if torch.rand(1).item() > 0.5:
            t_c, t_s = torch.flip(t_c, dims=[-1]), torch.flip(t_s, dims=[-1])
        if torch.rand(1).item() > 0.5:
            t_c, t_s = torch.flip(t_c, dims=[-2]), torch.flip(t_s, dims=[-2])
        if self.allow_rot90 and torch.rand(1).item() > 0.5:
            k = int(torch.randint(1, 4, (1,)).item())
            t_c, t_s = torch.rot90(t_c, k, dims=[-2, -1]), torch.rot90(t_s, k, dims=[-2, -1])
        return t_c.float(), t_s.float()


def _train_srm_linear(
    tr_pairs: list[tuple[str, str]], va_pairs: list[tuple[str, str]], cache: dict[str, np.ndarray], out_npz: Path
) -> float:
    def _featurize(pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for c_p, s_p in pairs:
            for p, y in ((c_p, 0), (s_p, 1)):
                if p not in cache:
                    with Image.open(p) as im:
                        cache[p] = np.array(im.convert("RGB"), dtype=np.uint8)
                xs.append(extract_srm_feature_vector(cache[p]))
                ys.append(y)
        return np.stack(xs), np.array(ys)

    x_tr, y_tr = _featurize(tr_pairs)
    x_va, y_va = _featurize(va_pairs)
    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(scaler.transform(x_tr), y_tr)
    va_probs = clf.predict_proba(scaler.transform(x_va))[:, 1]
    va_auc = float(roc_auc_score(y_va, va_probs))
    np.savez(
        out_npz,
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        coef=clf.coef_[0].astype(np.float32),
        intercept=np.array(clf.intercept_[0], dtype=np.float32),
    )
    print(f"[SRM+LogReg] saved {out_npz.name} | val AUC = {va_auc:.4f} (n_tr={len(y_tr)}, n_va={len(y_va)})")
    return va_auc


def _eval_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    c_logs, s_logs = [], []
    with torch.no_grad():
        for t_c, t_s in loader:
            c_logs.append(model(t_c.to(device)))
            s_logs.append(model(t_s.to(device)))
    return torch.cat(c_logs, dim=0), torch.cat(s_logs, dim=0)


def _calibrate(c_logits: torch.Tensor, s_logits: torch.Tensor) -> tuple[float, float, list[float]]:
    all_logits = torch.cat([c_logits, s_logits], dim=0)
    y = torch.cat([torch.zeros(len(c_logits)), torch.ones(len(s_logits))]).long().to(all_logits.device)
    crit = nn.CrossEntropyLoss()
    best_t, best_nll = 1.0, float("inf")
    for cand in np.linspace(0.3, 4.0, 75):
        loss = crit(all_logits / float(cand), y).item()
        if loss < best_nll:
            best_nll, best_t = loss, float(cand)
    energies = (-best_t * torch.logsumexp(c_logits / best_t, dim=-1)).cpu().numpy()
    ood_thr = float(np.percentile(energies, DEFAULT_CONFIG.ood_energy_percentile))
    clean_probs = torch.softmax(c_logits / best_t, dim=-1)[:, 1].cpu().numpy().tolist()
    return best_t, ood_thr, [round(float(p), 6) for p in clean_probs[:200]]


def _train_compact_cnn(
    tag: str,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    te_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    out_ckpt: Path,
    dataset_sha: str,
) -> dict:
    model = CompactSRMNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss()
    best_auc, best_state, history = -1.0, None, []

    for ep in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        tot = 0.0
        for t_c, t_s in tr_loader:
            b = t_c.size(0)
            x = torch.cat([t_c, t_s], dim=0).to(device)
            y = torch.cat([torch.zeros(b, dtype=torch.long), torch.ones(b, dtype=torch.long)]).to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        if device.type == "mps":
            torch.mps.empty_cache()

        c_l, s_l = _eval_logits(model, va_loader, device)
        probs = torch.softmax(torch.cat([c_l, s_l]), dim=-1)[:, 1].cpu().numpy()
        yv = np.concatenate([np.zeros(len(c_l)), np.ones(len(s_l))])
        va_auc = float(roc_auc_score(yv, probs))
        tr_loss = tot / max(1, len(tr_loader))
        dt = time.perf_counter() - t_ep
        history.append(
            {"epoch": ep + 1, "train_loss": round(tr_loss, 4), "val_auc": round(va_auc, 4), "sec": round(dt, 1)}
        )
        print(f"[{tag}] Epoch [{ep + 1}/{epochs}] loss={tr_loss:.4f} val_auc={va_auc:.4f} ({dt:.1f}s)", flush=True)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {"model": best_state, "model_type": "srm_cnn", "input_scale": 255.0, "val_auc": best_auc}, out_ckpt
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    c_val, s_val = _eval_logits(model, va_loader, device)
    t_cal, ood_cal, clean_scores = _calibrate(c_val, s_val)
    c_te, s_te = _eval_logits(model, te_loader, device)
    te_probs = torch.softmax(torch.cat([c_te, s_te]) / t_cal, dim=-1)[:, 1].cpu().numpy()
    te_y = np.concatenate([np.zeros(len(c_te)), np.ones(len(s_te))])
    te_auc = float(roc_auc_score(te_y, te_probs))

    ckpt_obj = {
        "model": best_state,
        "model_type": "srm_cnn",
        "input_scale": 255.0,
        "temperature": t_cal,
        "ood_threshold": ood_cal,
        "val_clean_scores": clean_scores,
        "dataset_sha256": dataset_sha,
        "val_auc": best_auc,
        "test_auc": te_auc,
    }
    torch.save(ckpt_obj, out_ckpt)
    print(
        f"[{tag}] saved {out_ckpt.name} | T={t_cal:.3f} ood={ood_cal:.3f} val_auc={best_auc:.4f} test_auc={te_auc:.4f}",
        flush=True,
    )
    return {
        "tag": tag,
        "val_auc": round(best_auc, 4),
        "test_auc": round(te_auc, 4),
        "T": round(t_cal, 3),
        "ood": round(ood_cal, 3),
        "history": history,
    }


def run_training(data_dir: Path, epochs: int = 20, batch_size: int = 8, lr: float = 1e-3, seed: int = 42) -> None:
    seed_everything(seed)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev)
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    tr_csv, va_csv, te_csv = (
        data_dir / "train_manifest.csv",
        data_dir / "val_manifest.csv",
        data_dir / "test_manifest.csv",
    )
    dataset_sha = hashlib.sha256((data_dir / "manifest.csv").read_bytes()).hexdigest()
    print(f"Device: {device} | Data: {data_dir} | sha256={dataset_sha[:12]}...")

    summary: dict = {"device": dev, "seed": seed, "dataset_sha256": dataset_sha, "models": {}}

    for tag, fmt, attacks, allow_rot90, lin_name, cnn_name in [
        ("png_spatial", "PNG", PIXEL_ATTACKS_PNG, True, "srm_linear_png.npz", "srm_cnn_png.pt"),
        ("jpeg_dct", "JPEG", PIXEL_ATTACKS_JPG, False, "srm_linear_jpg.npz", "srm_cnn_jpeg.pt"),
    ]:
        tr_p = _load_strict_pairs(tr_csv, "train", fmt, attacks)
        va_p = _load_strict_pairs(va_csv, "val", fmt, attacks)
        te_p = _load_strict_pairs(te_csv, "test", fmt, attacks)
        if not tr_p or not va_p or not te_p:
            print(f"[{tag}] skipped (empty split: tr={len(tr_p)}, va={len(va_p)}, te={len(te_p)})")
            continue
        cache: dict[str, np.ndarray] = {}
        lin_auc = _train_srm_linear(tr_p, va_p, cache, ckpt_dir / lin_name)
        tr_l = DataLoader(StrictPairDataset(tr_p, cache, allow_rot90), batch_size=batch_size, shuffle=True)
        va_l = DataLoader(StrictPairDataset(va_p, cache, False), batch_size=batch_size)
        te_l = DataLoader(StrictPairDataset(te_p, cache, False), batch_size=batch_size)
        res = _train_compact_cnn(tag, tr_l, va_l, te_l, epochs, lr, device, ckpt_dir / cnn_name, dataset_sha)
        res["srm_linear_val_auc"] = round(lin_auc, 4)
        summary["models"][tag] = res

    # Promote PNG CompactSRMNet ONLY if held-out test AUC clears >= 0.75
    png_res = summary["models"].get("png_spatial")
    if png_res and png_res["test_auc"] >= 0.75:
        dst = ckpt_dir / "stegoguard_stage2.pt"
        dst.write_bytes((ckpt_dir / "srm_cnn_png.pt").read_bytes())
        summary["promoted_stage2"] = "srm_cnn_png.pt"
        print(f"PROMOTED srm_cnn_png.pt -> {dst} (test_auc={png_res['test_auc']:.4f} >= 0.75)")
    else:
        summary["promoted_stage2"] = None
        print(f"NOT promoted: PNG test_auc={png_res['test_auc'] if png_res else 'N/A'} < 0.75 gate")

    (ckpt_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/div2k"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    args = p.parse_args()
    run_training(args.data_dir, args.epochs, args.batch_size, args.lr, args.seed)
