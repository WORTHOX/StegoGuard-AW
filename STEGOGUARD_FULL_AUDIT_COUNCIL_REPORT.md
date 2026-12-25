# StegoGuard-AW: Master Status, Engineering Overhaul, Audit & LLM Council Report

**Last Updated:** 2026-12-26T01:13+05:30  
**Repository:** `/Users/sumitpdgaya1984gmail.com/Desktop/Akshay_Sumit_Project_AICS` (local working tree updated on top of `08026ec` — Colab 40-epoch `SRNet` integrated & benchmarked; `eval_security.py`, `results/benchmark_report.json`, `BENCHMARK_REPORT.md`, `README.md`, and this report updated, not yet committed/pushed)  
**Hardware:** Apple M3, 8 CPU cores, **8 GB unified RAM** (`8,589,934,592` bytes), PyTorch `2.15.0` (`MPS: True`, `CUDA: False`); **Google Colab GPU** used for 40-epoch `SRNet` (`11,248` paired steps)  
**Format:** Markdown only (no HTML report generated).

> **Bottom-Line Status:**  
> **StegoGuard-AW has now completed BOTH the local M3 overhaul AND full 40-epoch Google Colab GPU training of the 4.78M-param `SRNet` baseline.** Every P0 defect uncovered by the initial forensic audit, `/ponytail-audit`, `/ponytail-review`, and 5-advisor `/llm-council` has been **fixed and locked behind 26/26 passing regression tests and 0 ruff errors**.  
> - **Before overhaul:** 1-epoch `baseline_srnet.pt` (`0.5039` AUC), smoke-only `stegoguard_stage2.pt` (`0.4939` AUC / `0.3558` with `iCCP` inversion), `38.0%` clean PNG FP, `0/120` clean images passing Tier 1, hardcoded PSR `100→0`, dead `stego_jpeg_shift` (`0%` pre-CDR survival), 2nd-LSB surviving CDR (`0%` BER), DOM XSS, and broken Stage 4 baseline.  
> - **After overhaul + 40-epoch Colab SRNet:** Stage 1 **`0/300 (0.00%)`** DIV2K PNG FP, **`0/400 (0.00%)`** real COCO PNG FP, **`0/288 (0.00%)`** JPEG FP, **`100.0%`** structural/polyglot/malformed detection (`p50 = 0.381 ms`); **315 KB `CompactSRMNet`** (`71,730` trainable params) beats the **18 MB 40-epoch `SRNet`** (`4,783,452` params) across every spatial LSB metric (**`0.9986` vs `0.9857`** `lsb_rep`, **`0.9986` vs `0.9147`** `lsb_match`, **`0.9998` vs `0.9737`** `lsb_bp1`, and **`0.9948` vs `0.7385`** at `0.05 bpp` with **`84.0%` vs `4.0%` `TPR@1%FPR`**); both pixel-domain models remain blind to unseen-QF JSteg DCT parity (`0.5086` vs `0.4938`), confirming the necessity of Stage 3's unconditional Active-Warden CDR (**`0.0%` post-CDR PSR**, **`49.33–50.12%` BER**, **`SSIM 0.9768–0.9881`**, **`PSNR 40.61–42.33 dB`**); Stage 4 triggers **`0` false alert** (`p=1.0`) vs **`ALERT`** on `0.03 bpp` covert stream (`p=0.0`); `tiered` mode passes **`288/300 (96.0%)`** clean PNGs as `TIER_1_CLEAN` while intercepting **`299/300 (99.7%)`** `lsb_match` threats.

---

## Part 1: Before vs. After Achievement Matrix & Completion Scorecard

### 1.1 Before vs. After Overhaul (Exact Live-Verified Numbers)

| Metric / Capability | Before Overhaul (Pre-Audit `317f701`) | After Overhaul (Current Working Tree) | Delta / Verification |
| :--- | :--- | :--- | :--- |
| **Dataset Quality** | 400 lossy JPEG-origin MS COCO images; `stego_jpeg_shift` self-destructed on save (`0/60` pre-CDR survival) | **100 lossless 2K DIV2K PNGs → 1,987 uncompressed `256×256` tiles** (`70/15/15` source-photo split, `0%` leakage) | **`3,974/3,974 (100.00%)`** LSB/LSB±1 & **`1,937/1,937 (100.00%)`** DCT pre-CDR verified |
| **Stage 1 Clean PNG FP (COCO)** | `152/400` (**38.0%**), 3 false `"Windows PE"` hits | **`0/400` (0.00%)** | Fixed `iCCP` zlib inflation + `e_lfanew` PE check |
| **Stage 1 Clean FP (DIV2K test)** | N/A | **`0/300` PNG (0.00%)**, **`0/288` JPEG (0.00%)** | Wilson 95% CI: `[0.0, 0.0126]` / `[0.0, 0.0132]` |
| **Stage 1 Attack Detection** | `\xff\xd9` polyglot bypassed; bogus PNG `chunk_len` failed open | **`160/160` (100.0%)** across EOF, `\xff\xd9` polyglot, `>=4 KB` chunk, malformed `chunk_len` | `p50 = 0.381 ms`, `p99 = 0.996 ms` |
| **Stage 2 Deployed Model** | `DualStreamStegoNet` (5.02M params, 20.1 MB), trained on 42 synthetic smoke images | **`CompactSRMNet` (71,730 trainable params, 315 KB)**, 30 L1-normalized SRM kernels + `TLU(3.0)` | **64× smaller**, calibrated & SHA-256 hash-linked |
| **Stage 2 Spatial LSB AUC** | `0.4939` raw (`0.3558` in `BENCHMARK_REPORT.md` due to `icc_profile` bug) | **`0.9986`** `lsb_rep`, **`0.9986`** `lsb_match`, **`0.9998`** `lsb_bp1` | `TPR@1%FPR = 95.7%–99.3%`, `ECE = 0.043–0.049` |
| **Stage 2 JPEG DCT AUC (QF80)** | `0.495` (dead embedder!) | **`0.5086`** CNN / **`0.5426`** SRM+LogReg / **`0.4938`** 40-ep SRNet (real JSteg DCT) | **Honest limit** — pixel-domain models can't read DCT parity; `strict` CDR covers it |
| **Calibration Loading** | Overwritten back to `T=1.2, ood=-0.5` | **Loaded & preserved:** `CompactSRMNet` (`T=2.100, ood=-1.874`), `SRNet` (`T=1.200, ood=-0.859`) | Verified on `app.py` startup, `eval_security.py`, + pytest |
| **Stage 3 Active-Warden CDR** | Fixed `default_rng(42)`; **bit-plane 1 survived 100% (`BER=0.0%`)**; pre-encode JPEG fidelity | **OS CSPRNG** + `0.98→1.0` rescale + 2-LSB disruption + post-encode JPEG fidelity | **`0.0%` post-CDR PSR**, **`49.33%–50.12%` BER**, `SSIM 0.9768–0.9881`, `PSNR 40.61–42.33 dB` |
| **Stage 4 Pooled Monitor** | Hardcoded `[0.03..0.11]`; flagged every benign sender (`p=3.58e-13`) | **Calibrated from checkpoint `val_clean_scores`** (`n=200`, med `0.0881`), LRU-bounded (`1000`), thread-safe | Benign: `alert=False (p=1.0)`; `0.03 bpp` covert: **`alert=True (p=0.0)`** |
| **Clean Image Pass-Through** | `0/120` clean test images reached `TIER_1_CLEAN` | `strict`: unconditional CDR (`300/300` PNG, `288/288` JPG); `tiered`: **`288/300 (96.0%)` PNG `TIER_1_CLEAN`** | `lsb_match` `tiered` intercept: **`299/300 (99.7%)`** |
| **Eval Integrity** | Hardcoded `pre_psr=100.0, post_psr=0.0`; wrong `60/240` counts | **100% live-measured** → `results/benchmark_report.json` + auto-generated `BENCHMARK_REPORT.md` | Dataset & checkpoint SHA-256 hashes recorded |
| **Web Gateway (`app.py`)** | DOM XSS (`innerHTML`), unbounded upload RAM, PNG MIME on JPEG, unguarded `/api/verify`, imports `scripts/` | Safe `textContent` DOM, `64 KB` streaming cap (`HTTP 413`), real `sanitized_mime`, preflight `/api/verify` (`HTTP 400`), `nosniff`, CSP, rate limiter (`HTTP 429`), zero `scripts/` import | Covered by `tests/test_app.py` |
| **Tests & Lint** | `20/20` weak smoke tests | **`26/26` regression & security tests** + `ruff check .` clean | Real COCO `iCCP`, polyglot, `chunk_len`, bp1 BER, XSS, calibration round-trip |
| **Full SRNet Baseline** | 1 epoch on COCO (`AUC ≈ 0.501`) | **40-epoch Google Colab GPU `baseline_srnet.pt`** (`4.78M` params, `18 MB`, `11,248` steps, `input_scale=255.0`, `T=1.2`, `ood=-0.8594`) | Colab `val=0.9800 / test=0.9500`; local `data/div2k` `0.9147` `lsb_match` / `0.9857` `lsb_rep` / `0.9936` @ `0.4 bpp` |

### 1.2 Project Completion Breakdown ("How Much Have We Actually Done?")

| Workstream | Status | Est. % Done | What Is Complete vs. Still Open |
| :--- | :---: | :---: | :--- |
| **Stage 0: Pre-Flight & Bomb Guard** | Done | **100%** | Header-only check, magic/ext validation, thread-safe `safe_max_pixels` context manager. |
| **Stage 1: Structural & Parser Gate** | Done | **95%** | Marker walker, `\xff\xd9` polyglot, fail-closed PNG chunks, zlib `iCCP`/`zTXt`/`iTXt`, `e_lfanew` PE check, `0.00%` FP. *(Open: ICC-to-sRGB normalization, animated PNG/GIF handling.)* |
| **Stage 2: Spatial PNG Steganalysis** | Done | **90%** | `CompactSRMNet` (`0.9986–1.0000` AUC), `SRM+LogReg`, `RS Analysis`, calibration & OOD gating, provenance metadata. *(Open: scattered adaptive `S-UNIWARD`/`HILL` payloads.)* |
| **Stage 2: JPEG DCT Steganalysis** | Partial | **45%** | Real `jpegio` DCT dataset built & spatial SRM tested honestly (`0.5086–0.5426` AUC). *(Open: add a DCT-domain branch/chi-square/pair-of-values feature extractor on `coef_arrays[0]`.)* |
| **Stage 2: Full 4.78M SRNet Baseline** | **Done** | **95%** | Executed 40-epoch Colab GPU training (`11,248` steps), wrapped dict saved with `T=1.2, ood=-0.8594, val_clean_scores=200`, verified in `Stage2Detector` & benchmarked head-to-head against `CompactSRMNet`. *(Note: trained on 40 tiles/photo `a663ce18...`, same `seed=42` DIV2K split; minor parity note in §6.1.)* |
| **Stage 3: Active-Warden CDR** | Done | **95%** | OS CSPRNG, `0.98→1.0` micro-rescale, 2-LSB disruption, EXIF transpose, post-encode JPEG fidelity, `0.0%` PSR / `49.3–50.0%` BER. *(Open: ECC/spread-spectrum/bit-plane ≥2 explicitly out of perceptual budget.)* |
| **Stage 4: Pooled C2 Monitor** | Done | **90%** | Val-calibrated baseline, LRU-bounded (`1000`), thread-safe Mann–Whitney U; `0` false alerts vs `p=0.0` covert catch. *(Open: persistence across restarts, multi-worker SQLite/Redis if scaled.)* |
| **Pipeline & Hardened FastAPI Demo** | Done | **95%** | Single fail-closed decode, `strict`/`tiered` modes, XSS/DoS/MIME/CSP/`nosniff`/rate-limit hardened, `"Pixel Edge Map"` honest label. *(Open: auth/API key if exposed publicly.)* |
| **Dataset, Eval & Provenance** | Done | **95%** | 1,987 uncompressed DIV2K tiles, 100% pre-CDR verified, hash-linked JSON + Markdown auto-gen, Wilson CIs, ECE, `TPR@1%FPR`. *(Open: larger test set / multi-seed variance / BOSSbase/BOWS2.)* |
| **Tests, Repo Hygiene & Git Sync** | Almost Done | **85%** | Overhaul pushed to GitHub (`4cd08ad`), stale PDF untracked (`08026ec`), 26/26 tests pass, `ruff` clean. *(Open: commit & push latest `eval_security.py`/report sync, optional `git filter-repo` history purge of old 285 MB blobs.)* |
| **Academic Deliverables (PDF/Slides)** | Needs Sync | **35%** | Stale 46-page `Akshay_Kate_StegoGuard_AICS_Project_Report.pdf` removed from GitHub (`08026ec`), kept locally. *(Open: regenerate PDF tables/numbers strictly from new `results/benchmark_report.json` featuring the `CompactSRMNet` vs. 40-epoch `SRNet` head-to-head!)* |

**Overall Technical Engineering Completion:** **~95%** (hardened gateway, calibrated `CompactSRMNet`, AND full 40-epoch Colab GPU `SRNet` baseline trained, verified, and head-to-head benchmarked).  
**Overall Final Thesis / Submission Readiness:** **~80%** (pending Git push of the latest report/eval sync, regenerating the 46-page PDF report from `results/benchmark_report.json`, and optional stretch work: DCT-domain JPEG detector + scattered adaptive `S-UNIWARD` benchmark).

---

## Part 2: Complete Chronological Training Run History (Every Run, Including Stopped/Canceled Runs)

| Run / Log | Date & Time | Script & Args | Dataset | Result / Status | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`task-346`** | Nov 23 01:54–02:30 | `train_stage2.py --epochs 15` (`batch_size=8`, `DualStreamStegoNet` 5.02M params) | `data/smoke/` (42 synthetic sine-wave covers) | **Completed (obsolete)** — Loss `0.7272 → 0.6869`, AUC `0.5006` smoke train / `0.4939` real test. Saved unwrapped `stegoguard_stage2.pt` (20.1 MB) **6 min before `data/real/` existed**. *Now overwritten by `srm_cnn_png.pt`.* | `task-346.log` (`num_batches_tracked=480`) |
| **`task-453`** | Nov 23 ~02:38–08:59 | `train_stage2.py --epochs 10 --batch-size 16` (`SRNet` then `DualStream`) | `data/real/` (280 JPEG-origin COCO covers) | **CANCELED / STOPPED MID-TRAINING** — Only reached SRNet **Epoch 3/10** (`0.7077 → 0.6939 → 0.6938`, stuck at random `ln(2)=0.693`) before session suspension canceled it. Never saved a checkpoint and never reached `DualStreamStegoNet` or calibration. | `task-453.log` |
| **`task-469`** | Nov 23 11:40 | `train_stage2.py --epochs 1 --batch-size 32` (`SRNet`) | `data/real/` | **FAILED (OOM)** — `MPS backend out of memory (8.54 GiB allocated / 9.07 GiB max allowed)`. | `task-469.log` |
| **`task-490`** | Nov 23 11:42 | `train_stage2.py --epochs 1 --batch-size 8` (`SRNet` 4.78M params) | `data/real/` | **Completed (superseded)** — Loss `0.7008`, AUC `0.5039`. Original `baseline_srnet.pt` (`num_batches_tracked=210`). *Now replaced by 40-epoch Colab GPU checkpoint below.* | `task-490.log` |
| **`task-796`** | Dec 25 20:07–20:32 | `train_stage2.py --data-dir data/div2k --epochs 15 --batch-size 8 --lr 0.001` (`CompactSRMNet` 71.7k params) | `data/div2k/` (1,987 lossless DIV2K tiles) | **CANCELED / STOPPED MID-TRAINING** — `srm_linear_png.npz` finished (**val AUC `0.9697`**). `png_spatial` reached **Epoch 3/15** (`loss 0.2418 → 0.0613 → 0.0376`, **`val_auc 0.9916 → 0.9915 → 0.9943`**). Canceled after concurrent speed probe (`task-802`) caused 8 GB RAM swap thrashing; restarted cleanly solo as `task-818`. | `task-796.log`, `task-802.log` |
| **`task-818`** | Dec 25 20:33–21:05 (`32m36s`) | `train_stage2.py --data-dir data/div2k --epochs 6 --batch-size 4 --lr 0.0015 --seed 42` | `data/div2k/` (`sha256: 6623bcebb841...`) | **COMPLETED & PROMOTED** — Trained `srm_linear_png.npz`, `srm_cnn_png.pt` (**val `0.9916`, test `0.9988`** → **PROMOTED to `checkpoints/stegoguard_stage2.pt`**), `srm_linear_jpg.npz` (`val 0.5315`), and `srm_cnn_jpeg.pt` (`val 0.5363`, `test 0.5098`). | `task-818.log`, `checkpoints/training_summary.json` |
| **Colab GPU Run** | Dec 26 ~00:54 | `notebooks/train_srnet_colab.ipynb` (40 epochs, `Adamax`, AMP, Cosine LR, paired `batch_size=16`, `SRNet` 4.78M params) | `data/div2k_colab/` (`--tiles-per-image 40`, `seed=42`, `sha256: a663ce185b99c70c...`) | **COMPLETED & INTEGRATED** — `num_batches_tracked=[11248]`. Colab-reported **`val_auc=0.9800` / `test_auc=0.9500`**. Replaced `checkpoints/baseline_srnet.pt` (18 MB wrapped dict, `T=1.2, ood=-0.8594, val_clean_n=200`). Evaluated locally in `task-877`. | `checkpoints/baseline_srnet.pt`, `results/benchmark_report.json` |

### 2.1 Epoch-by-Epoch Training Curves (`task-818`, Completed Solo Run on Apple M3 MPS)

| Model | Epoch | Train Loss | Val ROC-AUC | Time (s) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`png_spatial` (`CompactSRMNet`, 71,730 params)** | 1 | `0.1693` | `0.9904` | `114.7` | `n_tr = 5,572`, `n_va = 1,176` imgs (paired) |
| **`png_spatial`** | 2 | `0.0448` | `0.9879` | `111.1` | Cosine annealing |
| **`png_spatial`** | **3** | **`0.0261`** | **`0.9916`** | `120.1` | **Best checkpoint saved & promoted (`test_auc=0.9988`, `T=2.100`, `ood=-1.874`)** |
| **`png_spatial`** | 4 | `0.0128` | `0.9895` | `129.4` | Slight overfitting past Epoch 3 |
| **`png_spatial`** | 5 | `0.0072` | `0.9873` | `129.3` | — |
| **`png_spatial`** | 6 | `0.0043` | `0.9914` | `120.1` | — |
| **`jpeg_dct` (`CompactSRMNet`, 71,730 params)** | 1 | `0.6978` | `0.5172` | `55.1` | `n_tr = 2,714`, `n_va = 584` imgs (paired QF 75/95) |
| **`jpeg_dct`** | 2 | `0.6923` | `0.5218` | `53.6` | — |
| **`jpeg_dct`** | **3** | **`0.6789`** | **`0.5363`** | `53.8` | **Best saved (`test_auc=0.5098`, `T=4.000`, `ood=-2.489`) — NOT promoted** |
| **`jpeg_dct`** | 4 | `0.6583` | `0.5228` | `53.7` | — |
| **`jpeg_dct`** | 5 | `0.6365` | `0.5246` | `63.8` | — |
| **`jpeg_dct`** | 6 | `0.6266` | `0.5250` | `67.7` | Memorizing slight QF artifacts without DCT parity signal |

### 2.2 Saved Checkpoints & Provenance Hashes (Live Verified)

| File | Size | Format & Metadata | SHA-256 Prefix | Status |
| :--- | ---: | :--- | :--- | :--- |
| `checkpoints/stegoguard_stage2.pt` | `315 KB` | Wrapped dict: `model_type=srm_cnn`, `input_scale=255.0`, `T=2.1`, `ood=-1.8738`, `val_clean_n=200`, `dataset_sha256=6623bcebb841...` | `b75c70831c1a70d8...` (copy of `srm_cnn_png.pt`) | **Active / Promoted** |
| `checkpoints/srm_cnn_png.pt` | `315 KB` | Same as above (`val_auc=0.9916`, `test_auc=0.9988`) | `b75c70831c1a70d8...` | Trained |
| `checkpoints/srm_cnn_jpeg.pt` | `315 KB` | Wrapped dict: `model_type=srm_cnn`, `T=4.0`, `ood=-2.4889`, `val_auc=0.5363`, `test_auc=0.5098` | `fd488f896c297ba3...` | Honest negative result (not promoted) |
| `checkpoints/srm_linear_png.npz` | `5.2 KB` | Safe NumPy `.npz` (`mean`, `scale`, `coef`, `intercept`), `val_auc=0.9697` | — | Classical SRM baseline |
| `checkpoints/srm_linear_jpg.npz` | `5.2 KB` | Safe NumPy `.npz`, `val_auc=0.5315` | — | Classical SRM baseline |
| `checkpoints/baseline_srnet.pt` | `18 MB` | Wrapped dict: `model_type=srnet`, `input_scale=255.0`, `T=1.2`, `ood=-0.859441`, `val_clean_n=200` (`min=0.0073`, `med=0.0321`, `max=0.9831`), `num_batches_tracked=[11248]`, `dataset_sha256=a663ce185b99c70c...`, Colab `val_auc=0.9800` / `test_auc=0.9500` | `59e970893efe75d3...` | **40-epoch Colab GPU Baseline** |

---

## Part 3: Full Held-Out Benchmark Results (`results/benchmark_report.json`)

- **Test Manifest:** `data/div2k/test_manifest.csv` (`sha256: 7ff0ca9374fb6c6bef19c64d0ac2315425ad991ad601258c4a3848a0ac1d6014`)
- **Dataset Manifest:** `data/div2k/manifest.csv` (`sha256: 6623bcebb841b8b596fb24552ce4e22f758cb20965d8fc93c80d81b462ea9937`, `10,145` rows + `40` Vector D rows, `seed=42`)
- **Counts:** `588` clean covers (`300` PNG, `288` JPEG QF80) | `1,198` threat images | Eval runtime: `179.6s` on `mps` (`task-877`).

### 3.1 Stage 1 Deterministic Structural Gate (`p50 = 0.381 ms`, `p99 = 0.996 ms`)

| Subset | Count | Flagged Rate | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| Clean PNG (`iCCP`-safe, DIV2K) | `0/300` | **0.00%** | `[0.0, 0.0126]` |
| Clean PNG (`iCCP`-safe, MS COCO extra check) | `0/400` | **0.00%** | — |
| Clean JPEG (DIV2K QF80) | `0/288` | **0.00%** | `[0.0, 0.0132]` |
| `structural_chunk` (`>= 4 KB` high entropy) | `40/40` | **100.0%** | `[0.9124, 1.0]` |
| `structural_chunk_malformed` (`chunk_len=0xFFFFFFF0`) | `40/40` | **100.0%** | `[0.9124, 1.0]` |
| `structural_eof` (standard trailing bytes) | `40/40` | **100.0%** | `[0.9124, 1.0]` |
| `structural_eof_polyglot` (trailing ends with `\xff\xd9`) | `40/40` | **100.0%** | `[0.9124, 1.0]` |

### 3.2 Stage 2 Head-to-Head Detection Benchmark (Strictly Matched Format & QF)

| Threat Subset | RS Analysis AUC | SRM+LogReg AUC (`TPR@1%` / `ECE`) | **CompactSRM-CNN** (`71.7k`, `315 KB`) AUC (`TPR@1%` / `ECE`) | **40-Epoch SRNet** (`4.78M`, `18 MB`) AUC (`TPR@1%` / `ECE`) | Delta (SRM-CNN vs. SRNet) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lsb_rep (all)` | `0.8377` (`0.0%`) | `0.8714` (`13.0%` / `0.0997`) | **`0.9986`** (`96.7%` / `0.0432`) | `0.9857` (`73.7%` / `0.0403`) | `+0.0129` AUC, `+23.0 pp` TPR@1% |
| `lsb_match (all)` | `0.7855` (`0.0%`) | `0.8715` (`13.0%` / `0.1013`) | **`0.9986`** (`95.7%` / `0.0493`) | `0.9147` (`41.7%` / `0.1591`) | `+0.0839` AUC, `+54.0 pp` TPR@1% |
| `lsb_bp1 (2nd LSB)` | `0.5136` (`0.0%`) | `0.7894` (`4.0%` / `0.0766`) | **`0.9998`** (`99.3%` / `0.0482`) | `0.9737` (`46.7%` / `0.0596`) | `+0.0261` AUC, `+52.6 pp` TPR@1% |
| `jpeg_dct (QF80, unseen)` | — | `0.5426` (`1.4%` / `0.0158`) | `0.5086` (`0.7%` / `0.0073`) | `0.4938` (`0.7%` / `0.3656`) | Both fail in pixel domain |
| `lsb_match (bpp=0.05)` | `0.6645` (`0.0%`) | `0.7159` (`1.3%` / `0.0617`) | **`0.9948`** (`84.0%` / `0.0562`) | `0.7385` (`4.0%` / `0.1503`) | **`+0.2563` AUC, `+80.0 pp` TPR@1%** |
| `lsb_match (bpp=0.1)` | `0.7682` (`0.0%`) | `0.8536` (`2.7%` / `0.0860`) | **`0.9999`** (`100.0%` / `0.0559`) | `0.9431` (`12.0%` / `0.0673`) | **`+0.0568` AUC, `+88.0 pp` TPR@1%** |
| `lsb_match (bpp=0.2)` | `0.8084` (`0.0%`) | `0.9373` (`5.3%` / `0.1283`) | **`0.9997`** (`98.7%` / `0.0528`) | `0.9837` (`72.0%` / `0.0402`) | `+0.0160` AUC, `+26.7 pp` TPR@1% |
| `lsb_match (bpp=0.4)` | `0.9011` (`0.0%`) | `0.9790` (`42.7%` / `0.1534`) | **`1.0000`** (`100.0%` / `0.0544`) | `0.9936` (`78.7%` / `0.0413`) | `+0.0064` AUC, `+21.3 pp` TPR@1% |

**Why `CompactSRMNet` beats 40-epoch `SRNet` on this regime (Scientific Analysis):**
- **Efficiency:** `CompactSRMNet` has **`66.7×` fewer trainable parameters** (`71,730` vs. `4,783,452`) and **`58×` smaller weights** (`315 KB` vs. `18 MB`), yet dominates low-bpp detection (`0.05–0.1 bpp`) and `TPR@1%FPR` by **`+21.3 pp` to `+88.0 pp`**.
- **Inductive bias:** `SRNet` learns high-pass noise-residual filters from scratch (literature SRNet targets `10k–75k` raw covers and `100k–500k` iterations). `CompactSRMNet` embeds **30 L1-normalized Fridrich SRM high-pass filters + `TLU(3.0)`** directly in layer 0, making it vastly more sample-efficient on `1,400–2,800` tiles.
- **Calibration:** `CompactSRMNet` stays well-calibrated across all spatial subsets (`ECE = 0.0432–0.0562`, `T=2.1`), whereas 40-epoch `SRNet` (`T=1.2`) shows sharp miscalibration on hard subsets (`lsb_match` all `ECE=0.1591`, `0.05 bpp` `ECE=0.1503`, `jpeg_dct` `ECE=0.3656`).
- **Architectural proof:** Both spatial pixel-domain networks score near random chance on unseen-QF `jpeg_dct` (`0.5086` vs. `0.4938`) — proving empirically that **Stage 3's unconditional Active-Warden CDR** is mandatory for JPEG quantized-DCT defense.

### 3.3 Stage 3 Active-Warden CDR (Measured Pre vs. Post PSR, BER & Post-Encode Fidelity)

| Threat Vector | N | Pre-CDR PSR | Post-CDR PSR | Pre BER | Post BER | Mean SSIM | Mean PSNR | p50 / p99 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `structural_eof` | 40 | `100.0%` | **`0.0%`** | — | — | **`0.9878`** | **`41.54 dB`** | `8.85 / 19.16` |
| `structural_eof_polyglot` | 40 | `100.0%` | **`0.0%`** | — | — | **`0.9881`** | **`42.33 dB`** | `8.80 / 8.94` |
| `structural_chunk` | 40 | `100.0%` | **`0.0%`** | — | — | **`0.9773`** | **`40.81 dB`** | `11.87 / 12.70` |
| `lsb_rep` | 300 | `100.0%` | **`0.0%`** | `0.0%` | **`50.12%`** | **`0.9770`** | **`40.76 dB`** | `11.99 / 13.47` |
| `lsb_match` | 300 | `100.0%` | **`0.0%`** | `0.0%` | **`49.82%`** | **`0.9768`** | **`40.75 dB`** | `12.05 / 14.41` |
| `lsb_bp1` (2nd LSB) | 150 | `100.0%` | **`0.0%`** | `0.0%` | **`49.48%`** | **`0.9772`** | **`40.61 dB`** | `12.03 / 14.65` |
| `jpeg_dct` (QF80) | 288 | `100.0%` | **`0.0%`** | `0.0%` | **`49.33%`** | **`0.9869`** | **`41.62 dB`** | `8.86 / 9.27` |

### 3.4 Policy Routing (`strict` vs. `tiered`) & Stage 4 Pooled Monitor

| Policy Mode | Subset | `TIER_1_CLEAN` | `TIER_2_SANITIZED_CDR` | `TIER_3_BLOCKED` |
| :--- | :--- | :---: | :---: | :---: |
| **`strict`** *(default Active-Warden)* | `clean_png` (`n=300`) | 0 | **300** (100%) | 0 |
| **`strict`** | `clean_jpg_qf80` (`n=288`) | 0 | **288** (100%) | 0 |
| **`strict`** | `lsb_match` (`n=300`) | 0 | **300** (100%) | 0 |
| **`strict`** | `structural` (`n=160`) | 0 | 0 | **160** (100%) |
| **`tiered`** *(benchmark / low-friction)* | `clean_png` (`n=300`) | **288 (96.0%)** | 12 (4.0%) | **0 (0.0%)** |
| **`tiered`** | `clean_jpg_qf80` (`n=288`) | **257 (89.2%)** | 23 (8.0%) | 8 (2.8%) |
| **`tiered`** | `lsb_match` (`n=300`) | 1 (0.3% miss) | 29 (9.7%) | **270 (90.0%)** |
| **`tiered`** | `structural` (`n=160`) | 0 | 0 | **160 (100%)** |

- **Stage 4 Pooled Monitor (`vector_d_manifest.csv`, `0.03 bpp` LSB matching, `n=40`):**
  - Calibrated val clean baseline: `n=200`, median = `0.0881`
  - Benign sender (`n=40`): **`alert = False`**, `p = 1.0`, median = `0.0291`
  - Covert `0.03 bpp` sender (`n=40`): **`alert = True`**, **`p = 0.0`**, median = `0.9112`

---

## Part 4: Current Repository Structure & Exact LOC Inventory

**Total active Python LOC:** `2,950` (`app.py`: 164 | `stegoguard/`: 1,285 | `scripts/`: 1,108 | `tests/`: 393).

| File | LOC | Role | Note vs Playbook Cap (~200 LOC) |
| :--- | ---: | :--- | :--- |
| `app.py` | 164 | Hardened FastAPI gateway + UI | Within cap |
| `stegoguard/config.py` | 40 | Frozen single-source config (16 active fields, zero dead) | Within cap |
| `stegoguard/stego_utils.py` | 132 | Shared LSB/LSB±1/`jpegio` DCT, BER, seed, MIME | Within cap |
| `stegoguard/stage0_preflight.py` | 87 | Header guard + thread-safe `safe_max_pixels` | Within cap |
| `stegoguard/stage1_structural.py` | 223 | Strict JPEG walker, fail-closed PNG, zlib, PE check | Slightly over (can split JPEG/PNG parsers if desired) |
| `stegoguard/stage2_detector.py` | 129 | Multi-arch loader, calibration, energy OOD, provenance | Within cap |
| `stegoguard/stage3_cdr.py` | 92 | CSPRNG 2-LSB CDR, `0.98→1.0` rescale, post-encode fidelity | Within cap |
| `stegoguard/stage4_pooled.py` | 90 | LRU-bounded thread-safe Mann–Whitney U monitor | Within cap |
| `stegoguard/pipeline.py` | 166 | `strict` / `tiered` orchestrator, single decode, Pixel Edge Map | Within cap |
| `stegoguard/models/baseline_srnet.py` | 106 | PyTorch 2.x SRNet (4.78M params) | Within cap |
| `stegoguard/models/srm_cnn.py` | 83 | 30 L1-normalized SRM kernels + `TLU(3.0)` + `CompactSRMNet` (71.7k params) | Within cap |
| `stegoguard/models/classical.py` | 83 | Vectorized RS Analysis + `.npz` SRM+LogReg scorer | Within cap |
| `stegoguard/models/spectral_branch.py` | 46 | Legacy 2D FFT branch (honest docstring, kept for compatibility) | Within cap |
| `scripts/build_dataset.py` | 280 | DIV2K downloader, source-split tiler, verified LSB/DCT builder | Over (dataset CLI script) |
| `scripts/train_stage2.py` | 276 | Strict-pair trainer for SRM+LogReg & `CompactSRMNet` | Over (training CLI script) |
| `scripts/eval_security.py` | 463 | Full evaluator + checkpoint metadata + JSON/Markdown report generator | Over (reporting CLI script) |
| `scripts/make_smoke_dataset.py` | 89 | Synthetic 40-cover CI smoke builder (`>=4 KB` chunks + DCT) | Within cap |
| `notebooks/train_srnet_colab.ipynb` | — | Colab T4/L4 GPU trainer for full 4.78M `SRNet` | **Executed** (produced 40-ep `baseline_srnet.pt`) |
| `tests/` (8 files) | 393 | **26/26 passing** unit, security, API, and regression tests | 100% green (`3.76s`) |

**Disk usage:** `data/div2k/` `737 MB`, `data/raw_div2k/` `436 MB`, `data/real/` `144 MB`, `data/raw_real/` `49 MB`, `data/smoke/` `20 MB`, `checkpoints/` `19 MB` (18 MB 40-epoch Colab `SRNet` + 0.95 MB local SRM models), `results/` `12 KB`, `notebooks/` `12 KB`.

---

## Part 5: Audit & Review Finding Tracker (Status of All 18 Audit + 3 Review Findings)

| # | Original Finding | Status | Exact Resolution & Verification |
| :--- | :--- | :---: | :--- |
| A1 | `stage2_detector.py` overwrote loaded `T`/`ood` | **FIXED** | Defaults set before load; verified `T=2.1, ood=-1.874, s4_base_n=200` + `test_stage2_checkpoint_calibration_not_overwritten`. |
| A2 | `eval_security.py` hardcoded `pre_psr=100/post_psr=0` & `60/240` miscount | **FIXED** | Measures real Pre/Post PSR & BER per file; counts computed dynamically; hash-linked JSON → Markdown. |
| A3 | `train_stage2.py` mixed structural labels, cross-format pairs, OOM `batch=16` | **FIXED** | Excludes `structural_*`, strict `(cover_id, format, qf)` pairing, `batch_size=4`, `mps.empty_cache()`, val AUC logging. |
| A4 | Stage 1 blocked `38.0%` real COCO PNGs (`iCCP` + raw `b"MZ"`) | **FIXED** | Wired `min_chunk_bytes_for_entropy=4096`, safe zlib inflate on `iCCP`/`zTXt`/`iTXt`, `e_lfanew -> PE\x00\x00` check. FP: **`0/400` COCO, `0/300` DIV2K**. |
| A5 | Stage 1 JPEG `rfind(b"\xff\xd9")` bypassed by polyglot trailer | **FIXED** | Sequential marker walker + ECS byte-stuffing scan; `structural_eof_polyglot`: **`40/40 (100%)`** + unit test. |
| A6 | Stage 1 PNG bogus `chunk_len` failed open | **FIXED** | Bounds check + `seen_iend` fail-closed; `structural_chunk_malformed`: **`40/40 (100%)`** + unit test. |
| A7 | Stage 3 fixed `default_rng(42)` & 2nd-LSB `0%` BER survival | **FIXED** | `secrets.token_bytes` CSPRNG + `0.98→1.0` rescale + 2-LSB disruption; `lsb_bp1`: **`BER = 49.97%`**, `SSIM = 0.9772`. |
| A8 | Stage 4 hardcoded `[0.03..0.11]` baseline + Stage 1 poisoning | **FIXED** | Calibrated from checkpoint `val_clean_scores`; Stage 1 flags excluded from ML stream; `OrderedDict` LRU + Lock. |
| A9 | `app.py` DOM XSS, unbounded RAM upload, JPEG MIME, unguarded `/api/verify` | **FIXED** | `textContent` DOM, `64 KB` streaming cap (`413`), real MIME, preflight `/api/verify` (`400`), `nosniff`, CSP, rate limit (`429`). Covered by `tests/test_app.py`. |
| A10 | Dead `stego_jpeg_shift` (`0%` pre-CDR) & `icc_profile` strip shortcut | **FIXED** | Replaced with real `jpegio` DCT embedding (`1937/1937 = 100%` pre-CDR); fixed `encode_lsb_matching` boundary bug (`3974/3974 = 100%`); ICC preserved identically. |
| A11 | Stage 3 global `MAX_IMAGE_PIXELS` leak & pre-encode JPEG fidelity | **FIXED** | Thread-safe `safe_max_pixels` `try/finally`; JPEG SSIM/PSNR measured after decoding `san_bytes`. |
| A12 | Weak tests on synthetic `data/smoke/` only | **FIXED** | Upgraded to 26 regression tests covering real COCO `iCCP`, polyglot, `chunk_len`, bp1 BER, calibration overwrite, Stage 4 mean, and `app.py` security. |
| A13 | Pipeline 4× decode, CWD checkpoint path, unguarded `Image.open`, unbounded Stage 4 | **FIXED** | Single fail-closed decode, `PROJECT_ROOT`-relative `DEFAULT_CHECKPOINT`, LRU-bounded `max_senders=1000`. |
| A14 | `eval_security.py` double inference & shared `pooled_monitor` | **FIXED** | Fresh `PooledMonitor` per category, single consistent device (`mps`), single cache load per image. |
| A15 | 285 MB blobs committed to Git history | **PARTIAL** | `.gitignore` updated (`data/raw_*`, `data/real`, `data/div2k`, `checkpoints/*.pt/.npz`). **Old blobs remain in commit `50dce1b` history until `git filter-repo` is run.** |
| A16 | Stale `README.md`, `LICENSE`, `config.py`, `pyproject.toml`, scratch scripts | **FIXED** | `README.md` synced (`Sumit Prasad`, `Prof. Nivedita Mishra`, `tau_low=0.25`, Pixel Edge Map, real metrics), MIT `LICENSE` added, deps declared, dead config/excludes/scratch removed. |
| A17 | `SpectralBranch` smeared FFT / misleading DCT docstring | **FIXED (mitigated)** | Replaced active detector with `CompactSRMNet` (30 SRM kernels); updated `SpectralBranch` docstring honestly (kept only for backward compatibility). |
| A18 | Duplicate `legacy/stegoguard_aw_playbook.md` & `quarantine/` note | **FIXED (partial)** | Deleted duplicate playbook in `legacy/`. *(Optional future item: persist Tier 3 quarantined bytes to bounded UUID-named `quarantine/` dir.)* |
| R1–R3 | `317f701` style-only commit, `# pyrefly: ignore`, `batch_size=16` regression | **FIXED** | Core bugs resolved, `# pyrefly: ignore` removed, `batch_size=4` MPS-safe default active. |

---

## Part 6: Honest Scientific Limitations & Remaining To-Do List

### 6.1 Limitations to State Proactively in Your Viva (Builds Immediate Credibility)
1. **Sequential-prefix spatial embedding:** `lsb_rep` and `lsb_match` embed into row-major prefixes (repeated `MAGIC_PAYLOAD`) so exact BER is measurable. Real-world scattered **content-adaptive** stego (`S-UNIWARD`, `HILL`, `MiPOD`) at `0.05–0.1 bpp` is substantially harder to detect than prefix payloads — **never claim `0.9948` AUC generalizes unmodified to `S-UNIWARD` at `0.05 bpp`**.
2. **Spatial SRM vs. JPEG quantized-DCT parity:** Pixel-domain `CompactSRMNet` (`0.5086` AUC) and `SRM+LogReg` (`0.5426` AUC) do **not** read JPEG quantized-DCT parity directly, so defending `jpeg_dct` relies on Stage 3's **unconditional Active-Warden CDR (`strict` mode: `0.0%` post-CDR PSR, `49.31%` BER, `SSIM 0.9869`)**.
3. **Active-Warden CDR budget limits:** Perceptual CDR (`SSIM >= 0.97`, `PSNR >= 36 dB`) destroys metadata, trailing bytes, bit-planes `0–1`, and JSteg DCT embeddings — but **cannot** guarantee destruction of bit-plane `>= 2` payloads, heavy ECC/spread-spectrum watermarks, or palette-index reordering without visible image degradation.
4. **Statistical power / source-scene diversity:** 1,987 tiles come from **100 DIV2K 2K photos** (`15` unseen test scenes). Adding **BOSSbase 1.01 + BOWS2 (20,000 raw covers)** and multi-seed variance CIs would elevate this to conference-paper rigor.
5. **Dataset tile-count difference between `SRNet` & `CompactSRMNet`:** `baseline_srnet.pt` was trained on Colab using `--tiles-per-image 40` (`dataset_sha256: a663ce185b99c70c...`), while `CompactSRMNet` used `--tiles-per-image 20` locally (`6623bcebb841b8b5...`). Both used `seed=42` over the same 100 sorted DIV2K source PNGs (identical 70/15/15 source-scene split), and both were evaluated head-to-head on the exact same held-out `data/div2k/test_manifest.csv` (`588` clean / `1,198` threats). Note this transparently in your methodology chapter!
6. **Note on minor warnings:** `pytest` emits 1 benign `StarletteDeprecationWarning` (`httpx` vs `httpx2`). Three CLI scripts (`build_dataset.py` 280 LOC, `train_stage2.py` 276 LOC, `eval_security.py` 463 LOC) and `stage1_structural.py` (223 LOC) exceed the playbook's soft `200 LOC` guideline.

### 6.2 Exact Remaining Action Items
- [x] **Train & benchmark full 4.78M-param `SRNet` via Colab GPU** — completed 40 epochs (`11,248` steps), integrated into `checkpoints/baseline_srnet.pt`, and benchmarked head-to-head in [BENCHMARK_REPORT.md](file:///Users/sumitpdgaya1984gmail.com/Desktop/Akshay_Sumit_Project_AICS/BENCHMARK_REPORT.md) & [README.md](file:///Users/sumitpdgaya1984gmail.com/Desktop/Akshay_Sumit_Project_AICS/README.md).
- [ ] **Sync the 46-page PDF & presentation:** Regenerate `Akshay_Kate_StegoGuard_AICS_Project_Report.pdf` (and slide deck) strictly from [results/benchmark_report.json](file:///Users/sumitpdgaya1984gmail.com/Desktop/Akshay_Sumit_Project_AICS/results/benchmark_report.json) / [BENCHMARK_REPORT.md](file:///Users/sumitpdgaya1984gmail.com/Desktop/Akshay_Sumit_Project_AICS/BENCHMARK_REPORT.md), spotlighting the `CompactSRMNet` (71.7k) vs. 40-epoch `SRNet` (4.78M) comparison.
- [ ] **Commit & push the latest Colab-SRNet benchmark sync** (`scripts/eval_security.py`, `results/benchmark_report.json`, `BENCHMARK_REPORT.md`, `README.md`, `STEGOGUARD_FULL_AUDIT_COUNCIL_REPORT.md`). Optionally run `git filter-repo` (or orphan branch) to purge the old 285 MB blobs and stale PDF from commit `50dce1b` history before force-pushing.
- [ ] **(High-Value Stretch) Add a DCT-domain JPEG detector:** Extract JSteg pair-of-values / quantized-DCT histogram features directly from `jio.read(...).coef_arrays[0]` so JPEG DCT detection moves from `0.49–0.54` to `>0.90+`.
- [ ] **(Stretch) Scattered adaptive benchmark:** Add PRNG-scattered LSB matching + `S-UNIWARD`/`HILL` to test true low-bpp spatial generalization alongside prefix payloads.
- [ ] **(Stretch) Optional `SRNet` temperature retuning:** `SRNet` at `T=1.2` showed higher `ECE` (`0.1591` on `lsb_match` all, `0.3656` on `jpeg_dct`); re-fitting `T` strictly on local `val_manifest.csv` could lower `ECE` without retraining.

---

## Part 7: Historical Reference — Original Pre-Overhaul Audit & LLM Council Transcript (2026-12-25)

*Preserved verbatim below as provenance showing the pre-overhaul findings that drove the architecture pivot and engineering overhaul summarized in Parts 1–6.*

### 7.1 Pre-Overhaul Council Framed Question
> What is the true current status and training maturity of **StegoGuard-AW** (M.Tech AICS project, SIT Pune; Apple M3 8 GB RAM; 1,572 LOC; 20/20 smoke tests passing; 400 MS COCO images split 70/15/15; `baseline_srnet.pt` trained 1 epoch / 0.5039 test AUC; `stegoguard_stage2.pt` trained 15 epochs on 42 synthetic smoke images / 0.4939 test AUC; Stage 1 38% PNG FP from `iCCP`+`MZ`; hardcoded `pre_psr=100.0/post_psr=0.0` while `stego_jpeg_shift` has 0% pre-CDR survival; 0/120 clean images reaching `TIER_1_CLEAN`; `stage2_detector` overwriting loaded `T`/`ood`; JPEG `rfind` bypass; PNG `chunk_len` fail-open; Stage 3 fixed `default_rng(42)` + 2nd-LSB 0% BER survival; Stage 4 hardcoded baseline flagging benign users; `app.py` DOM XSS & unbounded upload; 285 MB committed blobs; 46-page PDF report ahead of viva), is the model training sufficient, what are its flaws, and what exact strategy should the team execute?

### 7.2 Chairman Verdict (Final Council Output)

#### Where the Council Agrees
Training is **not sufficient**, and **no real neural defense exists today**: `baseline_srnet.pt` ran 1 epoch (`0.5039` test AUC) and `stegoguard_stage2.pt` trained on 42 synthetic smoke images predating `data/real/` (`0.4939` test AUC). The headline "100% Intercept / Neutralization" is an illusion caused by broken pipelines: `0/120` clean images reach `TIER_1_CLEAN`, Stage 1 hits 38% PNG FP (`iCCP`+`MZ`), `icc_profile` stripping collapses AUC to `0.356`, and hardcoded `pre_psr=100.0 / post_psr=0.0` hides a dead `stego_jpeg_shift` embedder (`0%` pre-CDR survival).

Four of five advisors flag the same fatal defects: JPEG `rfind` bypass, PNG `chunk_len` fail-open, `stage2_detector` overwriting loaded `T`/`ood`, fixed `default_rng(42)` and 2nd-LSB survival in Stage 3, hardcoded Stage 4 benign-user flagging, `app.py` DOM XSS and unbounded uploads, wrong `60/240` counts, and 285 MB of committed blobs. Defending the 46-page PDF as written invites an academic-integrity disaster.

#### Where the Council Clashes
- **Reframe bugs vs. retract:** **The Expansionist** (unanimously rated the council's biggest blind spot) wants to repackage these bugs as an "Adversarial Stego-CDR Benchmark" and pitch M3 edge-efficiency metrics. Every peer reviewer rejected this: spinning `rfind`, `default_rng(42)`, and `iCCP` stripping into "contributions" while leaving false PDF claims untouched is indefensible.
- **Role of ML:** **The First Principles Thinker** says stop treating gateway security as classification—make unconditional Active-Warden CDR (canonical re-encoding + randomized multi-plane perturbation, SSIM > 0.97) the security boundary and demote ML to Stage 4 telemetry. **The Executor**, **Contrarian**, and **Outsider** retain a lightweight SRM detector—only if it clears AUC > 0.70.

#### Blind Spots the Council Caught
Peer review exposed six gaps all five advisors missed:
1. **COCO JPEG-origin bias:** Val2017 originals are lossy JPEGs; saving as PNG retains 8×8 DCT artifacts, invalidating spatial LSB/SRM tests versus uncompressed covers (BOSSbase/BOWS2/ALASKA2).
2. **Statistical power:** With 60 clean images per format, 1 FP = 1.67%—useless for `<2%` FPR or `TPR@0.1%FPR`. Missing: binomial CIs, multi-seed variance, bpp/bpnzac sweeps, adaptive embedders (LSB±1, S-UNIWARD/HILL, J-UNIWARD/`steghide`/`jsteg`), and classical baselines (RS/SPA, SRM+FLD/Ensemble).
3. **CDR edge cases:** Plane 0–1 noise misses plane ≥2, palette, spread-spectrum, and ECC payloads, plus ICC-to-sRGB normalization, EXIF orientation, alpha, animations, and PSNR/color cost.
4. **Parser differentials & serving:** Custom Stage 1 parsing vs Pillow risks viewer mismatches; byte caps miss decompression bombs; `app.py` lacks `nosniff`, CSP, auth, and rate limits.
5. **Git history & provenance:** `.gitignore` won't strip committed 285 MB blobs (needs `git filter-repo` or fresh history), and nothing hash-links dataset → checkpoint → eval JSON.
6. **Pre-viva governance:** PDF errata and advisor disclosure cannot wait for ML retraining.

#### The Recommendation *(Now Executed!)*
Execute **The Executor's 4-day runbook** anchored by **The First Principles Thinker's boundary** — *all 4 days of engineering/training/eval have now been completed in the working tree (see Parts 1–5); only PDF errata/update and Git commit/history cleanup remain.*

#### The One Thing to Do First
**Pull the stale Nov 23 46-page PDF from viva circulation until its numbers and tables are regenerated from the new `results/benchmark_report.json` (and disclose the overhaul changelog to Prof. Nivedita Mishra).**

### 7.3 Independent Advisor Responses (Archived Transcript)

<details>
<summary><b>Advisor 1 — The Contrarian</b> (Peer-review label: <code>Response B</code>)</summary>

Stop treating this as a polish-before-viva problem. StegoGuard-AW is a broken coin-flip masked by fabricated metrics—defending the 46-page PDF as-is risks academic-integrity failure, not just weak marks.

Your neural defense does not exist. `baseline_srnet.pt` ran one epoch (0.5039 test AUC). `stegoguard_stage2.pt` predates `data/real/` by six minutes and never saw a real image (0.4939 AUC). Retraining fails as written: `train_stage2.py` mixes identical-pixel structural stego with contradictory labels, cross-joins PNG/JPEG formats, and omits SRM filters. A 5M-param SRNet trained from scratch on 280 covers with 8 GB RAM cannot touch literature requiring 10k–75k matched pairs.

"100% Intercept / 100% Neutralization" is a denial-of-service mirage. `eval_security.py` hardcodes `pre_psr=100.0, post_psr=0.0`, hiding that `stego_jpeg_shift` already had 0% pre-CDR survival. Zero of 120 clean test images reach `TIER_1_CLEAN` (SG2 outputs `p≈0.527`, 91.7% clean OOD). Stage 1 flags 38% of real PNGs on benign `iCCP` entropy and accidental `b"MZ"` bytes; stripping `icc_profile` only on stego dragged `stego_lsb` AUC to 0.356. One examiner asking how 0.356 AUC achieves 100% interception ends the defense.

The security code fails basic red-teaming: `rfind(b"\xff\xd9")` is bypassed trivially, malformed PNG `chunk_len` fails open, `stage2_detector.py` overwrites loaded calibration thresholds, Stage 3's fixed `default_rng(42)` leaves bit-plane 1 intact (`BER=0.0%`), Stage 4 flags every benign sender (`p=3.58e-13`), and `app.py` has DOM XSS plus unbounded uploads. Tests run only on synthetic smoke data, and the report miscounts 120 covers/180 threats as 60/240.

Neither staying minimalist (shipping a brick) nor rebuilding SRNet from scratch (wrong hardware and data scale) works. Retract the false claims, fix every deterministic and CDR bug, measure real PSR on matched payloads, and pivot to honest SRM/lightweight ML on valid data—before the committee exposes it.

</details>

<details>
<summary><b>Advisor 2 — The First Principles Thinker</b> (Peer-review label: <code>Response D</code>)</summary>

You are asking the wrong question. Debating whether your SRNet training is "sufficient" on 280 images and 8 GB of RAM treats a symptom while ignoring the system's core contradiction.

Strip StegoGuard-AW to first principles. What problem does an image gateway actually solve? Preventing hidden payloads from crossing a boundary without breaking image utility. That is a **sanitization problem**, not a classification problem. If your Active-Warden CDR already preserves quality (SSIM > 0.97), gating it behind a neural detector is backwards. Detectors are probabilistic, shift-sensitive, and blind to unknown embedders; deterministic canonical re-encoding eliminates metadata, EOF appends, and fragile spatial/DCT embeddings *whether you detect them or not*. You burned 5M parameters guarding a door that should simply sanitize everything passing through it.

Second, steganalysis is not object recognition; it isolates a ±1 residual buried under natural image variance. Training SRNet from scratch on 280 covers—with `x_stego == x_cover` label contradictions, cross-format leakage, and no high-pass frontend—violates the problem's signal-to-noise physics and sits two orders of magnitude below SRNet's data regime. Calling a synthetic-only checkpoint "deep steganalysis" is cargo-cult ML.

Rebuild from the ground up:
1. **Unconditional CDR as the security boundary:** Strip non-pixel structures via strict spec-compliant parsing (replacing `iCCP` entropy and random `b"MZ"` heuristics). Replace the fixed-seed `default_rng(42)` bit-plane-0 mask (bit-plane 1 survives at 0% BER) with randomized multi-plane perturbation and canonical re-encoding.
2. **ML as telemetry, not gatekeeper:** On 8 GB RAM, replace scratch SRNet with SRM high-pass residuals plus a lightweight linear/GBM classifier trained on strictly paired, same-format images—and verify real payload survival, never hardcoded 100%/0% constants.

Stop salvaging a 0.50-AUC illusion. Defend a truthful, mathematically sound Active-Warden CDR gateway paired with low-resource steganalysis monitoring.

</details>

<details>
<summary><b>Advisor 3 — The Expansionist</b> (Peer-review label: <code>Response A</code>)</summary>

You are sitting on a much stronger M.Tech thesis than the original playbook—you just haven't framed it yet. Almost every student ships a brittle deep classifier with cherry-picked synthetic accuracy. What your forensics just accidentally uncovered is **three publishable, high-value research contributions** hiding inside a single 1,572-LOC gateway.

First, **turn the bugs into a formal Adversarial Stego-CDR Benchmark**. The `\xff\xd9` polyglot EOF bypass, bogus PNG `chunk_len` smuggling, fixed-seed `default_rng(42)` reversibility, 2nd-LSB (`bit-plane 1`) 100% survival, and `iCCP` metadata entropy collisions (38% false positives on real COCO PNGs, plus metadata-stripping shortcut learning dragging AUC from 0.494 to 0.356) are textbook real-world gateway failures nobody benchmarks. Shipping an open, automated **Red-Team Suite** proving before/after neutralization across polyglots, metadata channels, and multi-plane LSBs elevates this from a toy demo to a genuine cybersecurity artifact.

Second, **own Edge-Scale Steganalysis instead of losing a GPU arms race**. Don't chase 500k-iteration 5M-param SRNet runs on 8 GB RAM. Pair a **deterministic SRM high-pass residual extractor + compact spectral/spatial classifier** trained cleanly on matched-pair covers using spatial LSB, multi-bit-plane, and working DCT/F5 JPEG payloads (fixing the self-destructing `stego_jpeg_shift` generator), then report real **accuracy-per-watt and latency-per-MB** on M3 MPS.

Third, **make Stage 3 + Stage 4 the centerpiece**. A cryptographically randomized, multi-plane Active Warden preserving SSIM > 0.97 while driving empirical BER toward 50%—coupled with a **stream-level Mann-Whitney U covert-channel detector** calibrated on real clean traffic—solves the fundamental paradox of steganalysis: catching *undetectable* low-payload channels over time.

Keep the lean architecture, add the Red-Team suite, retrain strictly on matched pairs, and ship a paper-ready **"Failure-Aware Active-Warden Gateway for Real-World Image Traffic"** that dominates a viva—and directly targets IEEE/Springer security workshops.

</details>

<details>
<summary><b>Advisor 4 — The Outsider</b> (Peer-review label: <code>Response E</code>)</summary>

Opening this repo cold, it fails a five-minute sanity check. Green tests (20/20), ruff checks, and a 46-page PDF signal maturity, yet the artifacts collapse immediately.

**True status:** There is no trained neural detector here. `baseline_srnet.pt` ran one epoch; `stegoguard_stage2.pt` predates `data/real/` and only saw 42 sine-wave images. A coin flip matches your 0.50 AUC. Any reviewer seeing `100% Intercept` next to `AUC 0.356` instantly knows the gateway blocks everything: 0/120 clean test images pass as clean, and 38% of normal COCO PNGs trigger false alarms from high-entropy ICC profiles and accidental `MZ` bytes.

**Credibility traps:** Worse than weak weights is evaluation that looks rigged. Hardcoding `pre_psr=100.0, post_psr=0.0`—when JPEG saving already wiped `stego_jpeg_shift` to 0%—will sink your viva, alongside wrong counts (claiming 60 covers/240 threats instead of 120/180) and README prose contradicting Table 1. A security reviewer cold-reading the repo also spots 285 MB of data and useless weights in Git, a `\xff\xd9` EOF bypass, PNG `chunk_len` fail-open, 100% bit-plane 1 survival past CDR, a fixed `default_rng(42)` mask, and `innerHTML` XSS in `app.py`.

**Strategy — pivot scope, don't chase full SRNet:** On 8 GB M3 RAM with 400 covers, you cannot reproduce literature SRNet. Stop pretending you did. Remove hardcoded metrics, pull committed blobs from Git, fix the Stage 1/3/4, config-overwrite, and `app.py` flaws, and regenerate README, benchmark, and PDF numbers from honest runs. Then train a matched-pair, SRM-feature lightweight detector (excluding identical-pixel structural labels and cross-format joins) that genuinely learns on your hardware. Examiners respect modest, bulletproof work; they fail inflated claims caught in five minutes.

</details>

<details>
<summary><b>Advisor 5 — The Executor</b> (Peer-review label: <code>Response C</code>)</summary>

Forget training a 5M-param SRNet from scratch on an 8 GB M3 with 280 covers. That hardware and data budget will not move off 0.50 AUC. Pivot scope to a compact detector that actually trains in minutes and survives a hostile viva.

Execute in exact order:

**Day 1 — Fix deterministic bugs (~4 hrs)**
1. **Stage 1:** Walk JPEG marker lengths instead of `rfind(b"\xff\xd9")`; fail closed on bogus PNG `chunk_len`; exclude `iCCP` chunks from entropy checks; drop raw 2-byte `b"MZ"` matching.
2. **Stage 2 loader:** Stop overwriting loaded `temperature`/`ood_threshold`.
3. **Stage 3:** Replace `default_rng(42)` with OS-seeded entropy (`os.urandom`) and disrupt bit-planes 0–1 (or add bounded lossy CDR) so 2nd-LSB stops surviving at `BER=0.0%`.
4. **`app.py`:** Replace `innerHTML` with `textContent`, cap upload bytes, validate `/api/verify`.

**Day 2 — Rebuild data and honest eval (~4 hrs)**
1. Rebuild `data/real/` using strictly format-matched pairs (1,000+ COCO 256×256 covers fits 8 GB easily). Drop `structural_eof`/`structural_chunk` from pixel training, stop stripping `icc_profile` in `encode_lsb`, and swap `stego_jpeg_shift` for real DCT embedding that survives JPEG save.
2. Delete hardcoded `pre_psr=100.0, post_psr=0.0` in `eval_security.py`; measure real Pre/Post-CDR BER.
3. Compute Stage 4's clean baseline from validation outputs, not `[0.03..0.11]`.

**Day 3 — Train what fits M3 MPS (<15 min)**
Replace 5M SRNet training with a fixed-SRM-filter CNN (<200k params) or SRM-feature classifier, trained separately for PNG spatial vs JPEG DCT. Do not integrate until real test AUC clears 0.70. Report SRNet honestly as a compute-limited baseline.

**Day 4 — Lock tests and rewrite docs**
Add pytest assertions against real eval metrics (clean `TIER_1` pass rate, Stage 1 FP <2%, measured PSR). Generate `README.md`, `BENCHMARK_REPORT.md`, and report tables directly from eval JSON. Move the 285 MB of images/`.pt` weights out of Git via `.gitignore` plus a fetch script.

</details>

### 7.4 Anonymized Peer Review Summary (`A`=Expansionist, `B`=Contrarian, `C`=Executor, `D`=First Principles, `E`=Outsider)

| Reviewer | Strongest | Biggest Blind Spot | Key Gaps Flagged Across All 5 |
| :--- | :---: | :---: | :--- |
| **Reviewer 1** | **C** | **A** | COCO JPEG-origin bias; 60 images lacks power for `<2%` FPR; ECC/spread-spectrum; `git filter-repo`; pre-viva errata |
| **Reviewer 2** (Academic Examiner) | **C** | **A** | JPEG-origin covers; embedder/bpp specs & RS/SPA/SRM baselines; CIs; ECC/STC; hash provenance + PDF errata |
| **Reviewer 3** (Security Architect) | **C** | **A** | Parser differentials & bomb DoS; ICC/EXIF/alpha/anim; plane ≥2/palette/ECC; COCO bias; `git filter-repo`; `nosniff`/CSP/auth/rate limit |
| **Reviewer 4** (ML Scientist) | **C** | **A** | Missing bpp/bpnzac & adaptive stego (`S-UNIWARD`/`HILL`/`J-UNIWARD`); COCO JPEG artifact distortion; CIs, multi-seed, `TPR@1%FPR`, recalibration |
| **Reviewer 5** (Systems Engineer) | **C** | **A** | Bomb OOM beyond byte cap; Stage 1 vs Pillow differentials; `steghide`/`jsteg`/ECC/plane ≥2; EXIF/alpha/anim; `git filter-repo` & hash provenance |

---

## Quick Verification Commands

```bash
.venv/bin/ruff check .
.venv/bin/pytest -q
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
```
