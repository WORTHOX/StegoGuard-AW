# StegoGuard-AW: Active-Warden Hybrid Deep Learning Image Steganalysis

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-20%2F20%20passed-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade, defense-in-depth image steganalysis gateway combining multi-stage pre-flight security, byte-level structural verification, dual-stream deep neural networks with calibrated energy-based OOD gating, and Content Disarm & Reconstruction (Active Warden CDR).

Developed as part of the M.Tech AI & Cyber Security curriculum at **Symbiosis Institute of Technology (SIT), Pune** by **Akshay Kate** & **Sumit Kumar**.

---

## Architecture Overview

```
                      ┌─────────────────────────────────────────┐
                      │             Incoming Image              │
                      └────────────────────┬────────────────────┘
                                           │
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │    Stage 0: Pre-Flight Security Gate    │
                      │  Header-only checks, Decompression Bomb │
                      └────────────────────┬────────────────────┘
                                           │
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │     Stage 1: Structural Audit Gate      │
                      │   EOF trailer bytes, EXIF/tEXt chunks   │
                      └──────────────┬───────────────────┬──────┘
                                     │ Flagged           │ Clean
                                     │                   ▼
                                     │  ┌────────────────────────────────────────┐
                                     │  │      Stage 2: Dual-Stream Network      │
                                     │  │  Stream A: SRNet (Spatial Residuals)   │
                                     │  │  Stream B: 2D FFT (Spectral Anomalies) │
                                     │  │  + Temperature Scaling & Energy OOD   │
                                     │  └──────────────────┬─────────────────────┘
                                     │                     │
                                     ▼                     ▼
              ┌──────────────────────────────────────────────────────────────┐
              │                     3-Tier Policy Engine                     │
              ├────────────────────────┬───────────────────┬─────────────────┤
              │   Tier 1: CLEAN PASS   │  Tier 2: CDR WARDEN│ Tier 3: BLOCKED │
              │   P < 0.35 & In-Dist  │ Suspicious / OOD  │  Known Payload  │
              └────────────────────────┴─────────┬─────────┴─────────────────┘
                                                 │
                                                 ▼
                               ┌───────────────────────────────────┐
                               │     Stage 3: Active-Warden CDR    │
                               │ Micro-denoising + LSB destruction │
                               │   (0% PSR, SSIM > 0.99, > 45 dB)  │
                               └───────────────────────────────────┘
                                                 │
                                                 ▼
                               ┌───────────────────────────────────┐
                               │  Stage 4: Pooled Campaign Monitor │
                               │  Sliding-window Mann-Whitney U    │
                               └───────────────────────────────────┘
```

---

## Key Features

1. **Stage 0: Pre-Flight Gate (`stegoguard/stage0_preflight.py`)**
   - Header-only image inspection avoiding decompression bombs (`Image.MAX_IMAGE_PIXELS` safe containment).
   - Magic byte validation preventing polyglot extension spoofing.

2. **Stage 1: Structural Gate (`stegoguard/stage1_structural.py`)**
   - Scans trailing bytes past JPEG `0xFFD9` (EOI) and PNG `IEND`.
   - Shannon entropy audit on EXIF, XMP, ICC, and PNG ancillary chunks (`> 7.5` bits/byte flagged).
   - Embedded archive/executable signatures detection (ZIP, ELF, PE, PHP, scripts).

3. **Stage 2: Dual-Stream Deep Learning & OOD Gating (`stegoguard/stage2_detector.py`)**
   - **Stream A**: PyTorch 2.x implementation of `SRNet` capturing subtle spatial pixel noise residuals.
   - **Stream B**: 2D FFT radial spectrum branch capturing high-frequency and DCT domain shifts.
   - **Temperature Calibration & Free Energy Score**: $E(x) = -T \cdot \log \sum e^{z_i / T}$ flags Cover-Source Mismatch (CSM) into Tier 2 rather than causing false-negative leaks.

4. **Stage 3: Active-Warden CDR (`stegoguard/stage3_cdr.py`)**
   - Lossless metadata scrubbing (strips EXIF, ICC, comments, extra chunks).
   - Perceptual active sanitization (Gaussian micro-denoising + controlled dithering) eliminating 100% of spatial/frequency stego payloads with **SSIM > 0.99** and **PSNR > 45 dB**.

5. **Stage 4: Enterprise Pooled Campaign Monitor (`stegoguard/stage4_pooled.py`)**
   - In-memory per-sender sliding-window tracker executing one-sided Mann-Whitney U testing to detect low-bpp distributed covert channels.

---

## Empirical Security Benchmark (Real MS COCO Images)

Tested on **300 held-out images** (60 clean covers, 240 threat images across 3 categories) generated from 400 real MS COCO images under a strict **70/15/15 image-level split** (zero cover-twin leakage).

### Table 1: Detection & System Defense
| Threat Vector | Baseline AUC | StegoGuard AUC | Cover FPR | Baseline TPR | StegoGuard Tier-2/3 Intercept Rate | Effective Neutralization Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stego_structural` | 0.499 | **0.917** | 5.0% | 3.3% | **100.0%** | **100.0%** |
| `stego_lsb` | 0.504 | **0.356** | 5.0% | 3.3% | **100.0%** | **100.0%** |
| `stego_jpeg_shift (QF80)` | 0.506 | **0.495** | 5.0% | 5.0% | **100.0%** | **100.0%** |

### Table 2: Active Warden CDR Sanitization & Speed
| Threat Category | Pre-CDR PSR | Post-CDR PSR | Mean SSIM | Mean PSNR | p50 Latency (ms) | p99 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stego_structural` | 100.0% | **0.0%** | **0.9961** | **45.26 dB** | 9.20 ms | 10.76 ms |
| `stego_lsb` | 100.0% | **0.0%** | **0.9961** | **45.21 dB** | 12.48 ms | 13.13 ms |
| `stego_jpeg_shift (QF80)` | 100.0% | **0.0%** | **0.9962** | **45.28 dB** | 8.19 ms | 9.16 ms |

---

## Quickstart

### 1. Clone & Setup
```bash
git clone https://github.com/WORTHOX/Akshay_Sumit.git
cd Akshay_Sumit

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Run Tests
```bash
pytest -v tests/
```

### 3. Launch Live Interactive Gateway
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open [http://localhost:8000](http://localhost:8000) in your browser to test live image uploads, residual heatmaps, and CDR downloads.

---

## Authors & Citation
- **Akshay Kate** - Symbiosis Institute of Technology (SIT), Pune
- **Sumit Kumar** - Symbiosis Institute of Technology (SIT), Pune
- **Advisor**: Dr. [Faculty Advisor], Department of Artificial Intelligence & Machine Learning / Cyber Security
