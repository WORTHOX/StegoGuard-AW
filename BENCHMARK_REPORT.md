# StegoGuard-AW Honest Security Benchmark Report

Auto-generated from `results/benchmark_report.json` (zero hardcoded metrics).

- **Test manifest:** `data/div2k/test_manifest.csv` (`sha256`: `7ff0ca9374fb6c6b...`)
- **Counts:** `588` clean covers (`300` PNG, `288` JPEG) | `1198` threat images
- **Device:** `mps` | **Active Stage 2 Checkpoint:** `checkpoints/srm_cnn_png.pt`

## 1. Stage 1 Deterministic Structural Gate
| Subset | Count | Flagged Rate | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| Clean PNG (`iCCP`-safe) | 0/300 | **0.00%** | (0.0, 0.0126) |
| Clean JPEG | 0/288 | **0.00%** | (0.0, 0.0132) |
| `structural_chunk` | 40/40 | **100.0%** | (0.9124, 1.0) |
| `structural_chunk_malformed` | 40/40 | **100.0%** | (0.9124, 1.0) |
| `structural_eof` | 40/40 | **100.0%** | (0.9124, 1.0) |
| `structural_eof_polyglot` | 40/40 | **100.0%** | (0.9124, 1.0) |

Stage 1 Latency: **p50 = 0.381 ms**, **p99 = 0.996 ms**.

## 2. Stage 2 Detection Benchmark (Strictly Matched Format & QF)
| Threat Subset | RS AUC | SRM+LogReg AUC | CompactSRM-CNN AUC (TPR@1%FPR / ECE) | Baseline SRNet AUC (TPR@1%FPR / ECE) |
| :--- | :---: | :---: | :---: | :---: |
| `lsb_rep (all)` | 0.8377 | 0.8714 | 0.9986 (96.7% / 0.0432) | 0.9857 (73.7% / 0.0403) |
| `lsb_match (all)` | 0.7855 | 0.8715 | 0.9986 (95.7% / 0.0493) | 0.9147 (41.7% / 0.1591) |
| `lsb_bp1 (2nd LSB)` | 0.5136 | 0.7894 | 0.9998 (99.3% / 0.0482) | 0.9737 (46.7% / 0.0596) |
| `jpeg_dct (QF80)` | — | 0.5426 | 0.5086 (0.7% / 0.0073) | 0.4938 (0.7% / 0.3656) |
| `lsb_match (bpp=0.05)` | 0.6645 | 0.7159 | 0.9948 (84.0% / 0.0562) | 0.7385 (4.0% / 0.1503) |
| `lsb_match (bpp=0.1)` | 0.7682 | 0.8536 | 0.9999 (100.0% / 0.0559) | 0.9431 (12.0% / 0.0673) |
| `lsb_match (bpp=0.2)` | 0.8084 | 0.9373 | 0.9997 (98.7% / 0.0528) | 0.9837 (72.0% / 0.0402) |
| `lsb_match (bpp=0.4)` | 0.9011 | 0.9790 | 1.0000 (100.0% / 0.0544) | 0.9936 (78.7% / 0.0413) |

## 3. Stage 3 Active-Warden CDR (Measured Pre vs Post PSR, BER & Post-Encode Fidelity)
| Threat Vector | N | Pre-CDR PSR | Post-CDR PSR | Pre BER | Post BER | Mean SSIM | Mean PSNR | p50 / p99 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `structural_eof` | 40 | 100.0% | **0.0%** | — | **—** | **0.9878** | **41.54 dB** | 8.8 / 19.2 |
| `structural_eof_polyglot` | 40 | 100.0% | **0.0%** | — | **—** | **0.9881** | **42.33 dB** | 8.8 / 8.9 |
| `structural_chunk` | 40 | 100.0% | **0.0%** | — | **—** | **0.9773** | **40.81 dB** | 11.9 / 12.7 |
| `lsb_rep` | 300 | 100.0% | **0.0%** | 0.0% | **50.1%** | **0.9770** | **40.76 dB** | 12.0 / 13.5 |
| `lsb_match` | 300 | 100.0% | **0.0%** | 0.0% | **49.8%** | **0.9768** | **40.75 dB** | 12.1 / 14.4 |
| `lsb_bp1` | 150 | 100.0% | **0.0%** | 0.0% | **49.5%** | **0.9772** | **40.61 dB** | 12.0 / 14.7 |
| `jpeg_dct` | 288 | 100.0% | **0.0%** | 0.0% | **49.3%** | **0.9869** | **41.62 dB** | 8.9 / 9.3 |

## 4. Policy Routing (`strict` vs `tiered`)
| Mode | Subset | TIER_1_CLEAN | TIER_2_SANITIZED_CDR | TIER_3_BLOCKED |
| :--- | :--- | :---: | :---: | :---: |
| `strict` | `clean_png` (n=300) | 0 | 300 | 0 |
| `strict` | `clean_jpg_qf80` (n=288) | 0 | 288 | 0 |
| `strict` | `lsb_match` (n=300) | 0 | 300 | 0 |
| `strict` | `structural` (n=160) | 0 | 0 | 160 |
| `tiered` | `clean_png` (n=300) | 288 | 12 | 0 |
| `tiered` | `clean_jpg_qf80` (n=288) | 257 | 23 | 8 |
| `tiered` | `lsb_match` (n=300) | 1 | 29 | 270 |
| `tiered` | `structural` (n=160) | 0 | 0 | 160 |

## 5. Stage 4 Pooled Covert-Channel Monitor (0.03 bpp Vector D)
- Calibrated val clean baseline: `n=200`, median=`0.0881`
- Benign sender (`n=40`): alert=`False`, p=`1.0`, median=`0.0291`
- Covert 0.03 bpp sender (`n=40`): alert=`True`, p=`0.0`, median=`0.9112`
