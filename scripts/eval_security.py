"""Honest security & ML benchmark generating hash-linked results/benchmark_report.json and Markdown."""

import argparse
import csv
import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torchvision import transforms

from stegoguard.config import StegoGuardConfig
from stegoguard.models.classical import predict_srm_linear, rs_analysis_score
from stegoguard.pipeline import StegoGuardPipeline
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stage2_detector import Stage2Detector
from stegoguard.stage3_cdr import sanitize_image
from stegoguard.stage4_pooled import PooledMonitor
from stegoguard.stego_utils import MAGIC_PAYLOAD, bit_error_rate, decode_jpeg_dct, decode_lsb


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    if len(set(y_true.tolist())) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = tpr[fpr <= target_fpr]
    return float(ok.max()) if len(ok) else 0.0


def _ece(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1] if i < bins - 1 else probs <= edges[i + 1])
        if mask.any():
            total += float(mask.mean()) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return round(total, 4)


def _eval_stage1(rows: list[dict[str, str]]) -> dict:
    clean_png = [Path(r["path"]) for r in rows if r["label"] == "0" and r["format"] == "PNG"]
    clean_jpg = [Path(r["path"]) for r in rows if r["label"] == "0" and r["format"] == "JPEG"]
    struct_rows = [r for r in rows if r["attack_type"].startswith("structural_")]

    def _run(paths: list[Path]) -> tuple[int, list[float]]:
        hits, lats = 0, []
        for p in paths:
            res = inspect_structural(p)
            hits += int(res.flagged)
            lats.append(res.latency_ms)
        return hits, lats

    fp_p, lp = _run(clean_png)
    fp_j, lj = _run(clean_jpg)
    by_attack: dict[str, dict] = {}
    all_slat: list[float] = []
    for atk in sorted({r["attack_type"] for r in struct_rows}):
        ps = [Path(r["path"]) for r in struct_rows if r["attack_type"] == atk]
        tp, la = _run(ps)
        all_slat.extend(la)
        by_attack[atk] = {
            "tp": tp,
            "n": len(ps),
            "tpr": round(tp / max(1, len(ps)), 4),
            "ci95": _wilson_ci(tp, len(ps)),
        }

    lats = lp + lj + all_slat
    return {
        "clean_png_fp": f"{fp_p}/{len(clean_png)}",
        "clean_png_fpr": round(fp_p / max(1, len(clean_png)), 4),
        "clean_png_ci95": _wilson_ci(fp_p, len(clean_png)),
        "clean_jpg_fp": f"{fp_j}/{len(clean_jpg)}",
        "clean_jpg_fpr": round(fp_j / max(1, len(clean_jpg)), 4),
        "clean_jpg_ci95": _wilson_ci(fp_j, len(clean_jpg)),
        "attacks": by_attack,
        "p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
        "p99_ms": round(float(np.percentile(lats, 99)), 3) if lats else 0.0,
    }


def _ckpt_meta(path: Path, det: Stage2Detector | None) -> dict:
    if not path.is_file():
        return {"path": str(path), "sha256": ""}
    raw = torch.load(path, map_location="cpu", weights_only=True)
    fmt = "wrapped_dict" if isinstance(raw, dict) and "model" in raw else "raw_state_dict"
    meta: dict = {"path": str(path), "sha256": _sha256(path), "format": fmt}
    if det is not None:
        meta.update(
            {
                "model_type": det.model_type,
                "input_scale": det.input_scale,
                "temperature": det.temperature,
                "ood_threshold": round(det.ood_threshold, 6),
                "dataset_sha256": det.dataset_sha256,
            }
        )
    if fmt == "wrapped_dict":
        for k in ("val_auc", "test_auc"):
            if k in raw:
                meta[k] = round(float(raw[k]), 4)
    return meta


def _score_models(
    rows: list[dict[str, str]],
    det_png: Stage2Detector | None,
    det_jpg: Stage2Detector | None,
    det_srnet: Stage2Detector | None,
) -> dict:
    to_t = transforms.ToTensor()
    lin_png = Path("checkpoints/srm_linear_png.npz")
    lin_jpg = Path("checkpoints/srm_linear_jpg.npz")

    arr_cache: dict[str, np.ndarray] = {}
    t_cache: dict[str, torch.Tensor] = {}

    def _get(p: str) -> tuple[np.ndarray, torch.Tensor]:
        if p not in arr_cache:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                arr_cache[p] = np.array(rgb, dtype=np.uint8)
                t_cache[p] = to_t(rgb).unsqueeze(0)
        return arr_cache[p], t_cache[p]

    results: dict[str, dict] = {}
    cov_png = [r for r in rows if r["label"] == "0" and r["format"] == "PNG"]
    cov_jpg = [r for r in rows if r["label"] == "0" and r["format"] == "JPEG"]
    subsets = [
        ("lsb_rep (all)", cov_png, [r for r in rows if r["attack_type"] == "lsb_rep"], "PNG"),
        ("lsb_match (all)", cov_png, [r for r in rows if r["attack_type"] == "lsb_match"], "PNG"),
        ("lsb_bp1 (2nd LSB)", cov_png, [r for r in rows if r["attack_type"] == "lsb_bp1"], "PNG"),
        ("jpeg_dct (QF80)", cov_jpg, [r for r in rows if r["attack_type"] == "jpeg_dct"], "JPEG"),
    ]
    for bpp in ("0.05", "0.1", "0.2", "0.4"):
        th = [r for r in rows if r["attack_type"] == "lsb_match" and r["bpp"] == bpp]
        if th:
            subsets.append((f"lsb_match (bpp={bpp})", cov_png, th, "PNG"))

    for name, covs, threats, fmt in subsets:
        if not covs or not threats:
            continue
        y = np.array([0] * len(covs) + [1] * len(threats))
        items = covs + threats
        entry: dict[str, dict] = {}

        if fmt == "PNG":
            s_rs = np.array([rs_analysis_score(_get(r["path"])[0]) for r in items])
            entry["rs_analysis"] = {
                "auc": round(float(roc_auc_score(y, s_rs)), 4),
                "tpr_at_1pct_fpr": round(_tpr_at_fpr(y, s_rs), 4),
            }

        lin_p = lin_png if fmt == "PNG" else lin_jpg
        if lin_p.is_file():
            s_lin = np.array([predict_srm_linear(_get(r["path"])[0], lin_p) for r in items])
            entry["srm_linear"] = {
                "auc": round(float(roc_auc_score(y, s_lin)), 4),
                "tpr_at_1pct_fpr": round(_tpr_at_fpr(y, s_lin), 4),
                "ece": _ece(y, s_lin),
            }

        det = det_png if fmt == "PNG" else det_jpg
        if det is not None:
            s_cnn = np.array([det.predict(_get(r["path"])[1]).prob_stego for r in items])
            entry["srm_cnn"] = {
                "auc": round(float(roc_auc_score(y, s_cnn)), 4),
                "tpr_at_1pct_fpr": round(_tpr_at_fpr(y, s_cnn), 4),
                "ece": _ece(y, s_cnn),
            }

        if det_srnet is not None:
            s_sr = np.array([det_srnet.predict(_get(r["path"])[1]).prob_stego for r in items])
            entry["baseline_srnet"] = {
                "auc": round(float(roc_auc_score(y, s_sr)), 4),
                "tpr_at_1pct_fpr": round(_tpr_at_fpr(y, s_sr), 4),
                "ece": _ece(y, s_sr),
            }

        results[name] = entry
    return results


def _eval_cdr(rows: list[dict[str, str]], cfg: StegoGuardConfig) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for atk, fmt, kind in [
        ("structural_eof", "JPEG", "struct"),
        ("structural_eof_polyglot", "JPEG", "struct"),
        ("structural_chunk", "PNG", "struct"),
        ("lsb_rep", "PNG", "lsb0"),
        ("lsb_match", "PNG", "lsb0"),
        ("lsb_bp1", "PNG", "lsb1"),
        ("jpeg_dct", "JPEG", "dct"),
    ]:
        paths = [Path(r["path"]) for r in rows if r["attack_type"] == atk]
        if not paths:
            continue
        pre_surv = post_surv = 0
        pre_bers, post_bers, ssims, psnrs, lats = [], [], [], [], []
        for p in paths:
            if kind == "struct":
                pre_surv += int(inspect_structural(p, cfg).flagged)
                cdr = sanitize_image(p, mode="active_warden", fmt=fmt, config=cfg)
                post_surv += int(inspect_structural(cdr.sanitized_bytes, cfg).flagged)
            elif kind in ("lsb0", "lsb1"):
                bp = 0 if kind == "lsb0" else 1
                with Image.open(p) as im:
                    rec_pre = decode_lsb(im, len(MAGIC_PAYLOAD), bit_plane=bp)
                pre_surv += int(rec_pre == MAGIC_PAYLOAD)
                pre_bers.append(bit_error_rate(MAGIC_PAYLOAD, rec_pre))
                cdr = sanitize_image(p, mode="active_warden", fmt=fmt, config=cfg)
                with Image.open(io.BytesIO(cdr.sanitized_bytes)) as sim:
                    rec_post = decode_lsb(sim, len(MAGIC_PAYLOAD), bit_plane=bp)
                post_surv += int(rec_post == MAGIC_PAYLOAD)
                post_bers.append(bit_error_rate(MAGIC_PAYLOAD, rec_post))
            else:
                rec_pre = decode_jpeg_dct(p, len(MAGIC_PAYLOAD))
                pre_surv += int(rec_pre == MAGIC_PAYLOAD)
                pre_bers.append(bit_error_rate(MAGIC_PAYLOAD, rec_pre))
                cdr = sanitize_image(p, mode="active_warden", fmt=fmt, config=cfg)
                rec_post = decode_jpeg_dct(cdr.sanitized_bytes, len(MAGIC_PAYLOAD))
                post_surv += int(rec_post == MAGIC_PAYLOAD)
                post_bers.append(bit_error_rate(MAGIC_PAYLOAD, rec_post))
            ssims.append(cdr.ssim)
            psnrs.append(cdr.psnr)
            lats.append(cdr.latency_ms)
        out[atk] = {
            "n": len(paths),
            "pre_psr_pct": round(pre_surv / len(paths) * 100.0, 2),
            "post_psr_pct": round(post_surv / len(paths) * 100.0, 2),
            "pre_ber_pct": round(float(np.mean(pre_bers)) * 100.0, 2) if pre_bers else None,
            "post_ber_pct": round(float(np.mean(post_bers)) * 100.0, 2) if post_bers else None,
            "mean_ssim": round(float(np.mean(ssims)), 4),
            "mean_psnr_db": round(float(np.mean(psnrs)), 2),
            "p50_ms": round(float(np.percentile(lats, 50)), 2),
            "p99_ms": round(float(np.percentile(lats, 99)), 2),
        }
    return out


def _eval_policy_and_stage4(
    rows: list[dict[str, str]], vec_d_csv: Path, det_png: Stage2Detector | None
) -> tuple[dict, dict]:
    if det_png is None:
        return {}, {}
    policy_stats: dict[str, dict] = {}
    clean_png = [Path(r["path"]) for r in rows if r["label"] == "0" and r["format"] == "PNG"]
    clean_jpg = [Path(r["path"]) for r in rows if r["label"] == "0" and r["format"] == "JPEG"]
    for mode in ("strict", "tiered"):
        cfg = StegoGuardConfig(policy_mode=mode)
        mode_out: dict[str, dict] = {}
        for label, ps in [
            ("clean_png", clean_png),
            ("clean_jpg_qf80", clean_jpg),
            ("lsb_match", [Path(r["path"]) for r in rows if r["attack_type"] == "lsb_match"]),
            ("structural", [Path(r["path"]) for r in rows if r["attack_type"].startswith("structural_")]),
        ]:
            if not ps:
                continue
            pipe = StegoGuardPipeline(config=cfg, detector=det_png, pooled_monitor=PooledMonitor())
            tiers: dict[str, int] = {"TIER_1_CLEAN": 0, "TIER_2_SANITIZED_CDR": 0, "TIER_3_BLOCKED": 0}
            for p in ps:
                tiers[pipe.inspect(p).tier] += 1
            mode_out[label] = {"n": len(ps), **tiers}
        policy_stats[mode] = mode_out

    s4_out: dict = {}
    if vec_d_csv.is_file() and det_png.val_clean_scores:
        to_t = transforms.ToTensor()
        with open(vec_d_csv) as f:
            vd_paths = [Path(r["path"]) for r in csv.DictReader(f)]
        mon = PooledMonitor(min_samples=20, baseline_scores=det_png.val_clean_scores)
        benign_res = None
        for p in clean_png[: len(vd_paths)]:
            with Image.open(p) as im:
                s = det_png.predict(to_t(im.convert("RGB")).unsqueeze(0)).prob_stego
            benign_res = mon.record("clean_sender", s)
        covert_res = None
        for p in vd_paths:
            with Image.open(p) as im:
                s = det_png.predict(to_t(im.convert("RGB")).unsqueeze(0)).prob_stego
            covert_res = mon.record("covert_sender", s)
        s4_out = {
            "baseline_n": len(det_png.val_clean_scores),
            "baseline_median": round(float(np.median(det_png.val_clean_scores)), 4),
            "benign_sender": {
                "n": len(clean_png[: len(vd_paths)]),
                "alert": benign_res.alert if benign_res else False,
                "p_value": round(benign_res.p_value, 6) if benign_res else 1.0,
                "median": round(benign_res.median_score, 4) if benign_res else 0.0,
            },
            "covert_sender_003bpp": {
                "n": len(vd_paths),
                "alert": covert_res.alert if covert_res else False,
                "p_value": round(covert_res.p_value, 6) if covert_res else 1.0,
                "median": round(covert_res.median_score, 4) if covert_res else 0.0,
            },
        }
    return policy_stats, s4_out


def _render_markdown(report: dict) -> str:
    s1 = report["stage1"]
    lines = [
        "# StegoGuard-AW Honest Security Benchmark Report",
        "",
        "Auto-generated from `results/benchmark_report.json` (zero hardcoded metrics).",
        "",
        f"- **Test manifest:** `{report['test_manifest']}` (`sha256`: `{report['test_manifest_sha256'][:16]}...`)",
        f"- **Counts:** `{report['counts']['clean_covers']}` clean covers (`{report['counts']['clean_png']}` PNG, `{report['counts']['clean_jpg']}` JPEG) | `{report['counts']['threats']}` threat images",
        f"- **Device:** `{report['device']}` | **Active Stage 2 Checkpoint:** `{report['checkpoints'].get('srm_cnn_png', {}).get('path', 'none')}`",
        "",
        "## 1. Stage 1 Deterministic Structural Gate",
        "| Subset | Count | Flagged Rate | 95% Wilson CI |",
        "| :--- | :---: | :---: | :---: |",
        f"| Clean PNG (`iCCP`-safe) | {s1['clean_png_fp']} | **{s1['clean_png_fpr'] * 100:.2f}%** | {s1['clean_png_ci95']} |",
        f"| Clean JPEG | {s1['clean_jpg_fp']} | **{s1['clean_jpg_fpr'] * 100:.2f}%** | {s1['clean_jpg_ci95']} |",
    ]
    for atk, d in s1["attacks"].items():
        lines.append(f"| `{atk}` | {d['tp']}/{d['n']} | **{d['tpr'] * 100:.1f}%** | {d['ci95']} |")
    lines.append(f"\nStage 1 Latency: **p50 = {s1['p50_ms']:.3f} ms**, **p99 = {s1['p99_ms']:.3f} ms**.")

    lines += [
        "",
        "## 2. Stage 2 Detection Benchmark (Strictly Matched Format & QF)",
        "| Threat Subset | RS AUC | SRM+LogReg AUC | CompactSRM-CNN AUC (TPR@1%FPR / ECE) | Baseline SRNet AUC (TPR@1%FPR / ECE) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sub, m in report["detection"].items():
        rs = f"{m['rs_analysis']['auc']:.4f}" if "rs_analysis" in m else "—"
        sl = f"{m['srm_linear']['auc']:.4f}" if "srm_linear" in m else "—"
        sc = (
            f"{m['srm_cnn']['auc']:.4f} ({m['srm_cnn']['tpr_at_1pct_fpr'] * 100:.1f}% / {m['srm_cnn']['ece']:.4f})"
            if "srm_cnn" in m
            else "—"
        )
        sr = (
            f"{m['baseline_srnet']['auc']:.4f} ({m['baseline_srnet']['tpr_at_1pct_fpr'] * 100:.1f}% / {m['baseline_srnet']['ece']:.4f})"
            if "baseline_srnet" in m
            else "—"
        )
        lines.append(f"| `{sub}` | {rs} | {sl} | {sc} | {sr} |")

    lines += [
        "",
        "## 3. Stage 3 Active-Warden CDR (Measured Pre vs Post PSR, BER & Post-Encode Fidelity)",
        "| Threat Vector | N | Pre-CDR PSR | Post-CDR PSR | Pre BER | Post BER | Mean SSIM | Mean PSNR | p50 / p99 ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for atk, d in report["cdr"].items():
        pre_b = f"{d['pre_ber_pct']:.1f}%" if d["pre_ber_pct"] is not None else "—"
        post_b = f"{d['post_ber_pct']:.1f}%" if d["post_ber_pct"] is not None else "—"
        lines.append(
            f"| `{atk}` | {d['n']} | {d['pre_psr_pct']:.1f}% | **{d['post_psr_pct']:.1f}%** | {pre_b} | **{post_b}** | **{d['mean_ssim']:.4f}** | **{d['mean_psnr_db']:.2f} dB** | {d['p50_ms']:.1f} / {d['p99_ms']:.1f} |"
        )

    if report["policy"]:
        lines += [
            "",
            "## 4. Policy Routing (`strict` vs `tiered`)",
            "| Mode | Subset | TIER_1_CLEAN | TIER_2_SANITIZED_CDR | TIER_3_BLOCKED |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        for mode, subs in report["policy"].items():
            for label, t in subs.items():
                lines.append(
                    f"| `{mode}` | `{label}` (n={t['n']}) | {t['TIER_1_CLEAN']} | {t['TIER_2_SANITIZED_CDR']} | {t['TIER_3_BLOCKED']} |"
                )

    if report["stage4"]:
        s4 = report["stage4"]
        lines += [
            "",
            "## 5. Stage 4 Pooled Covert-Channel Monitor (0.03 bpp Vector D)",
            f"- Calibrated val clean baseline: `n={s4['baseline_n']}`, median=`{s4['baseline_median']}`",
            f"- Benign sender (`n={s4['benign_sender']['n']}`): alert=`{s4['benign_sender']['alert']}`, p=`{s4['benign_sender']['p_value']}`, median=`{s4['benign_sender']['median']}`",
            f"- Covert 0.03 bpp sender (`n={s4['covert_sender_003bpp']['n']}`): alert=`{s4['covert_sender_003bpp']['alert']}`, p=`{s4['covert_sender_003bpp']['p_value']}`, median=`{s4['covert_sender_003bpp']['median']}`",
        ]
    return "\n".join(lines) + "\n"


def evaluate(test_manifest: Path, vec_d_manifest: Path, out_json: Path, out_md: Path) -> dict:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    with open(test_manifest) as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") in ("test", None)]
    for r in rows:
        r.setdefault("format", "JPEG" if r["path"].lower().endswith((".jpg", ".jpeg")) else "PNG")

    png_ckpt = Path("checkpoints/srm_cnn_png.pt")
    if not png_ckpt.is_file():
        png_ckpt = Path("checkpoints/stegoguard_stage2.pt")
    jpg_ckpt = Path("checkpoints/srm_cnn_jpeg.pt")
    srnet_ckpt = Path("checkpoints/baseline_srnet.pt")
    det_png = Stage2Detector(weights_path=png_ckpt, device=dev) if png_ckpt.is_file() else None
    det_jpg = Stage2Detector(weights_path=jpg_ckpt, device=dev) if jpg_ckpt.is_file() else None
    det_srnet = Stage2Detector(weights_path=srnet_ckpt, device=dev) if srnet_ckpt.is_file() else None

    cfg = StegoGuardConfig()
    clean_png_n = sum(1 for r in rows if r["label"] == "0" and r["format"] == "PNG")
    clean_jpg_n = sum(1 for r in rows if r["label"] == "0" and r["format"] == "JPEG")
    threat_n = sum(1 for r in rows if r["label"] == "1")

    t0 = time.perf_counter()
    report = {
        "device": dev,
        "test_manifest": str(test_manifest),
        "test_manifest_sha256": _sha256(test_manifest),
        "checkpoints": {
            "srm_cnn_png": _ckpt_meta(png_ckpt, det_png),
            "srm_cnn_jpg": _ckpt_meta(jpg_ckpt, det_jpg),
            "baseline_srnet": _ckpt_meta(srnet_ckpt, det_srnet),
        },
        "counts": {
            "clean_covers": clean_png_n + clean_jpg_n,
            "clean_png": clean_png_n,
            "clean_jpg": clean_jpg_n,
            "threats": threat_n,
        },
        "stage1": _eval_stage1(rows),
        "detection": _score_models(rows, det_png, det_jpg, det_srnet),
        "cdr": _eval_cdr(rows, cfg),
    }
    policy_stats, s4_stats = _eval_policy_and_stage4(rows, vec_d_manifest, det_png)
    report["policy"] = policy_stats
    report["stage4"] = s4_stats
    report["eval_seconds"] = round(time.perf_counter() - t0, 2)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    md = _render_markdown(report)
    out_md.write_text(md)
    print(md)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test-manifest", type=Path, default=Path("data/div2k/test_manifest.csv"))
    p.add_argument("--vector-d-manifest", type=Path, default=Path("data/div2k/vector_d_manifest.csv"))
    p.add_argument("--out-json", type=Path, default=Path("results/benchmark_report.json"))
    p.add_argument("--out-md", type=Path, default=Path("BENCHMARK_REPORT.md"))
    args = p.parse_args()
    evaluate(args.test_manifest, args.vector_d_manifest, args.out_json, args.out_md)
