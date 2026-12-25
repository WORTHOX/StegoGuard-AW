# StegoGuard-AW: Active-Warden Hybrid Image Steganalysis Gateway

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An Active-Warden, defense-in-depth image steganalysis gateway combining strict container/parser security, unconditional canonical Content Disarm & Reconstruction (CDR), a compact 30-kernel SRM high-pass residual CNN (`71,730` trainable parameters, **315 KB**) trained on uncompressed DIV2K tiles, calibrated energy-based Out-of-Distribution (OOD) gating, and a sender-level Mann–Whitney U pooled covert-channel monitor.

Developed for the M.Tech. AI in Cyber Security (AICS) programme at **Symbiosis Institute of Technology (SIT), Pune** by **Akshay Aniruddha Kate** & **Sumit Prasad** under the guidance of **Prof. Nivedita Mishra**.

---

## Architecture & Policy Modes

- **Stage 0 (`stegoguard/stage0_preflight.py`):** Header-only magic/extension check, size cap (`max_file_mb = 20`), and thread-safe decompression-bomb guard (`safe_max_pixels`, `max_pixels = 25_000_000`).
- **Stage 1 (`stegoguard/stage1_structural.py`):** Sequential JPEG marker walker (catching `\xff\xd9` polyglot EOF appends), bounds-checked PNG chunk parser failing closed on malformed `chunk_len` or missing `IEND`, zlib-inflated `iCCP`/`zTXt`/`iTXt` inspection (`min_chunk_bytes_for_entropy = 4096`), and validated DOS/PE (`e_lfanew -> PE\x00\x00`) plus script/archive signature checks.
- **Stage 2 (`stegoguard/stage2_detector.py`, `stegoguard/models/srm_cnn.py`):** Fixed L1-normalized 30-kernel Fridrich SRM high-pass frontend with TLU truncation (`±3.0`) and a `71,730`-param depthwise-separable CNN (`CompactSRMNet`). Saves and restores temperature calibration (`T`), energy OOD threshold, `val_clean_scores`, `input_scale`, `model_type`, and dataset SHA-256 provenance cleanly.
- **Stage 3 (`stegoguard/stage3_cdr.py`):** Active-Warden CDR using EXIF orientation normalization, `0.98 → 1.0` Lanczos micro-rescale, OS-CSPRNG (`secrets.token_bytes`) 2-LSB disruption (bit-planes `0` and `1`), and canonical re-encoding (`JPEG QF = 92`). Fidelity (SSIM/PSNR) is measured *after* JPEG re-encoding on the exact returned bytes.
- **Stage 4 (`stegoguard/stage4_pooled.py`):** Thread-safe, LRU-bounded (`max_senders = 1000`) sliding-window Mann–Whitney U monitor calibrated from the loaded checkpoint's `val_clean_scores` (no hardcoded baseline).
- **Orchestrator (`stegoguard/pipeline.py`):** Single fail-closed image decode supporting two modes from `stegoguard/config.py`:
  - `policy_mode = "strict"` *(default)*: Stage 1 attacks → `TIER_3_BLOCKED`; all valid images receive unconditional Active-Warden CDR (`TIER_2_SANITIZED_CDR`) while Stage 2 + Stage 4 run as non-blocking telemetry/SOC alerting.
  - `policy_mode = "tiered"`: `prob_stego < tau_low (0.25)` and in-distribution → `TIER_1_CLEAN` (`lossless_strip`); uncertain or OOD → `TIER_2_SANITIZED_CDR`; `prob_stego >= tau_high (0.85)` and in-distribution → `TIER_3_BLOCKED`.
- **Explainability Label:** Tier 3 / alert views emit a lightweight 16×16 grayscale gradient **Pixel Edge Map** (explicitly labeled as such, not Grad-CAM).

---

## Verified Benchmark (Held-Out Uncompressed DIV2K Test Split)

All tables below come verbatim from `results/benchmark_report.json` (`test_manifest_sha256: 7ff0ca9374fb6c6b...`, **588 clean covers** `[300 PNG, 288 JPEG]` and **1,198 threat images**, strictly split 70/15/15 by **source 2K photo ID** across 100 DIV2K scenes; **100.00%** pre-CDR payload survival verified on `3974/3974` LSB/LSB±1 and `1937/1937` `jpegio` quantized-DCT samples). See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for full Wilson 95% CIs and latency details.

### 1. Stage 1 Deterministic Structural Gate (`p50 = 0.381 ms`, `p99 = 0.996 ms`)
| Subset | Count | Flagged Rate | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| Clean PNG (`iCCP`-safe) | 0/300 | **0.00%** | (0.0, 0.0126) |
| Clean JPEG | 0/288 | **0.00%** | (0.0, 0.0132) |
| `structural_chunk` (`>=4 KB`) | 40/40 | **100.0%** | (0.9124, 1.0) |
| `structural_chunk_malformed` | 40/40 | **100.0%** | (0.9124, 1.0) |
| `structural_eof` | 40/40 | **100.0%** | (0.9124, 1.0) |
| `structural_eof_polyglot` (`\xff\xd9`) | 40/40 | **100.0%** | (0.9124, 1.0) |

*(Also verified **0/400 (0.00%)** false positives on clean real MS COCO PNGs containing zlib-compressed `iCCP` profiles, down from 152/400 = 38.0% prior to hardening.)*

### 2. Stage 2 Detection (Strictly Matched Format & QF)
| Threat Subset | RS AUC | SRM+LogReg AUC | CompactSRM-CNN AUC (`TPR@1%FPR` / `ECE`) | 40-Epoch SRNet AUC (`TPR@1%FPR` / `ECE`) |
| :--- | :---: | :---: | :---: | :---: |
| `lsb_rep (all)` | 0.8377 | 0.8714 | **0.9986** (96.7% / 0.0432) | 0.9857 (73.7% / 0.0403) |
| `lsb_match (all)` | 0.7855 | 0.8715 | **0.9986** (95.7% / 0.0493) | 0.9147 (41.7% / 0.1591) |
| `lsb_bp1 (2nd LSB)` | 0.5136 | 0.7894 | **0.9998** (99.3% / 0.0482) | 0.9737 (46.7% / 0.0596) |
| `jpeg_dct (QF80, unseen)` | — | 0.5426 | 0.5086 (0.7% / 0.0073) | 0.4938 (0.7% / 0.3656) |
| `lsb_match (bpp=0.05)` | 0.6645 | 0.7159 | **0.9948** (84.0% / 0.0562) | 0.7385 (4.0% / 0.1503) |
| `lsb_match (bpp=0.1)` | 0.7682 | 0.8536 | **0.9999** (100.0% / 0.0559) | 0.9431 (12.0% / 0.0673) |
| `lsb_match (bpp=0.2)` | 0.8084 | 0.9373 | **0.9997** (98.7% / 0.0528) | 0.9837 (72.0% / 0.0402) |
| `lsb_match (bpp=0.4)` | 0.9011 | 0.9790 | **1.0000** (100.0% / 0.0544) | 0.9936 (78.7% / 0.0413) |

### 3. Stage 3 Active-Warden CDR (Measured Pre vs Post PSR, BER & Post-Encode Fidelity)
| Threat Vector | N | Pre-CDR PSR | Post-CDR PSR | Pre BER | Post BER | Mean SSIM | Mean PSNR | p50 / p99 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `structural_eof` | 40 | 100.0% | **0.0%** | — | — | **0.9878** | **41.54 dB** | 8.8 / 19.2 |
| `structural_eof_polyglot` | 40 | 100.0% | **0.0%** | — | — | **0.9881** | **42.33 dB** | 8.8 / 8.9 |
| `structural_chunk` | 40 | 100.0% | **0.0%** | — | — | **0.9773** | **40.81 dB** | 11.9 / 12.7 |
| `lsb_rep` | 300 | 100.0% | **0.0%** | 0.0% | **50.1%** | **0.9770** | **40.76 dB** | 12.0 / 13.5 |
| `lsb_match` | 300 | 100.0% | **0.0%** | 0.0% | **49.8%** | **0.9768** | **40.75 dB** | 12.1 / 14.4 |
| `lsb_bp1` | 150 | 100.0% | **0.0%** | 0.0% | **49.5%** | **0.9772** | **40.61 dB** | 12.0 / 14.7 |
| `jpeg_dct` | 288 | 100.0% | **0.0%** | 0.0% | **49.3%** | **0.9869** | **41.62 dB** | 8.9 / 9.3 |

### 4. Policy Routing (`strict` vs `tiered`) & Stage 4 Pooled Monitor (`0.03 bpp` Vector D)
- **`strict` mode:** `clean_png` 300/300 CDR, `clean_jpg_qf80` 288/288 CDR, `lsb_match` 300/300 CDR, `structural` 160/160 BLOCKED.
- **`tiered` mode:** `clean_png` **288/300 (96.0%)** `TIER_1_CLEAN` (12 CDR, **0** blocked); `clean_jpg_qf80` 257/288 `TIER_1_CLEAN` (23 CDR, 8 blocked); `lsb_match` **299/300 (99.7%)** intercepted (270 blocked, 29 CDR, 1 miss); `structural` 160/160 BLOCKED.
- **Stage 4 (calibrated val baseline `n=200`, median `0.0881`):** Benign sender (`n=40`): `alert=False`, `p=1.0`, median `0.0291`. Covert `0.03 bpp` sender (`n=40`): **`alert=True`, `p=0.0`, median `0.9112`**.

---

## Honest Limitations & Scope Boundaries
1. **Sequential-prefix spatial embedding:** `lsb_rep` and `lsb_match` embed in row-major prefix order (repeated `MAGIC_PAYLOAD`) so decoders measure exact BER cleanly; scattered adaptive embedders (`S-UNIWARD`, `HILL`) at low bpp are significantly harder to detect.
2. **Spatial SRM vs JPEG DCT:** Spatial pixel-domain SRM (`CompactSRMNet` / `SRM+LogReg`) does not directly inspect JPEG quantized-DCT coefficient parity (`jpeg_dct QF80` AUC `0.5086`–`0.5426`). Defending JPEG DCT stego therefore relies on Stage 3's **unconditional Active-Warden CDR** (`Post-CDR PSR = 0.0%`, `BER = 49.3%`) in `strict` mode.
3. **CDR residual limits:** Perceptual Active-Warden CDR (`SSIM >= 0.97`, `PSNR >= 36 dB`) disarms metadata, trailing bytes, bit-planes `0–1`, and JSteg quantized-DCT embeddings. Heavy error-correcting codes (ECC), spread-spectrum, palette-index reordering, or payloads hidden in bit-planes `>= 2` exceed the lossless perceptual budget.
4. **40-epoch Colab GPU SRNet baseline:** `checkpoints/baseline_srnet.pt` (`4,783,452` params, 18 MB, `input_scale=255.0`, `T=1.2`, `ood=-0.8594`) was trained via [notebooks/train_srnet_colab.ipynb](notebooks/train_srnet_colab.ipynb) on DIV2K (`--tiles-per-image 40`, `seed=42`, `dataset_sha256: a663ce185b99c70c...`, Colab-reported `val_auc=0.9800` / `test_auc=0.9500`, `11,248` steps). With **66× fewer trainable parameters** (`71,730` vs `4,783,452`), `CompactSRMNet` outperforms scratch-trained `SRNet` sharply at low embedding rates (`0.05 bpp`: `0.9948` vs `0.7385` AUC; `TPR@1%FPR`: `84.0%` vs `4.0%`) due to its fixed 30-kernel SRM + `TLU(3.0)` inductive bias, while both pixel-domain models remain blind to unseen-QF JSteg DCT parity (`0.5086` vs `0.4938`).

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Build uncompressed DIV2K tiled dataset (~2,000 lossless 256x256 PNG tiles)
python scripts/build_dataset.py --raw-dir data/raw_div2k --out data/div2k --tiles-per-image 20 --download

# 2. Train local M3 models (SRM+LogReg + 71k-param CompactSRMNet)
python scripts/train_stage2.py --data-dir data/div2k --epochs 6 --batch-size 4 --lr 0.0015

# 3. Run honest held-out benchmark -> results/benchmark_report.json & BENCHMARK_REPORT.md
python scripts/eval_security.py --test-manifest data/div2k/test_manifest.csv --vector-d-manifest data/div2k/vector_d_manifest.csv

# 4. Run linter & regression tests
ruff check .
pytest -q

# 5. Launch hardened FastAPI live gateway
uvicorn app:app --host 0.0.0.0 --port 8000
```

For full **4.78M-param SRNet** training on Google Colab GPU (Adamax, AMP, cosine LR, calibration, and `Stage2Detector`-compatible export), open [notebooks/train_srnet_colab.ipynb](notebooks/train_srnet_colab.ipynb).

---

## Authors
- **Akshay Aniruddha Kate** — M.Tech. AICS, Symbiosis Institute of Technology (SIT), Pune
- **Sumit Prasad** — M.Tech. AICS, Symbiosis Institute of Technology (SIT), Pune
- **Faculty Guide:** Prof. Nivedita Mishra
