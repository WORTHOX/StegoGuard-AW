# StegoGuard-AW: Active-Warden Hybrid Deep Learning Image Steganalysis
**M.Tech AI in Cybersecurity (AICS) — Complete Project Itinerary, Procedure & SWE-3 Engineering Playbook**

---

## 1. Project Identity (Ready for AICS Submission Sheet)

* **Project Title:** *StegoGuard-AW: Defense-in-Depth Image Steganalysis and Active-Warden Content Disarm & Reconstruction (CDR) Against Multi-Vector Stegomalware*
* **Problem Statement:** Traditional deep learning steganalysis detectors (such as standalone SRNet or SiaStegNet) operate solely on decoded RGB pixels and assume matched cover-source distributions. Consequently, they are trivially bypassed by real-world container/metadata steganography (EXIF/PNG chunks, EOF trailing payloads), degrade sharply under Cover-Source Mismatch (unseen JPEG quality factors and camera pipelines), and remain vulnerable to adversarial steganography and ultra-low-payload split exfiltration. This project designs a hardened, multi-stage Active-Warden security pipeline combining sandboxed pre-flight checks, deterministic structural analysis, dual-stream domain-hardened deep steganalysis with Out-of-Distribution (OOD) gating, perceptually lossless Content Disarm & Reconstruction (CDR), and stateful pooled behavioral monitoring.
* **Application Domain:** Digital Forensics / Data Loss Prevention (DLP) / AI Security
* **Mapped SDG:** SDG 9 – Industry, Innovation and Infrastructure
* **SDG Justification:** Protects digital enterprise infrastructure, media pipelines, and multimodal AI gateways against covert malware delivery and stealth data exfiltration through resilient, defense-in-depth AI security controls.
* **Dataset Sources:** BOSSbase / ALASKA2 (Kaggle subset) + Custom Multi-Vector Benchmark Suite (EOF/EXIF injection, LSB spatial stego, multi-QF JPEG DCT stego, and surrogate adversarial stego).
* **Baseline Reference Repository:** `albblgb/Deep-Steganalysis` (demoted from standalone project to the Baseline Spatial Detector inside Stage 2).

---

## 2. Coding Standards, Ergonomics & "Minimum Viable Lines" Manifesto

Every line of code is a liability you must debug, test, and explain during your viva. Write **SWE-3 production-ergonomic Python**: crisp, flat, typed, readable, and brutally minimal.

### 2.1 The Golden Rules (Strict Adherence Required)
1. **Minimum Lines to Meet Spec (Zero Bloat):** Do not write speculative abstractions, factory patterns, base-class hierarchies, or "just-in-case" hooks. If a requirement can be solved cleanly in a 15-line pure function, **never** turn it into a 120-line class.
2. **File Size Cap:** Keep every module under **150–200 lines of code (LOC)** (excluding imported baseline neural network definitions from `albblgb/Deep-Steganalysis`). If a file grows beyond 200 LOC, split by clear data boundary—never by arbitrary boilerplate.
3. **Flat Over Nested (Guard Clauses First):** Return or raise early on invalid inputs. Avoid nesting deeper than **2 indentation levels**.
4. **Pure Functions + Typed Data Contracts:** Prefer stateless functions operating on immutable `@dataclass(frozen=True, slots=True)` or `TypedDict` payloads over stateful objects with hidden mutations.
5. **Vectorize Everything:** Never write Python `for` loops over image pixels, DCT blocks, or tensor batches. Use vectorized `numpy`, `scipy`, or `torch` operations.
6. **Standard Library & Battle-Tested Primitives First:** Use `pathlib.Path` (never `os.path`), `struct`, `math`, `PIL`, `torch`, `scipy.stats`, and `fastapi`. Do not wrap standard APIs in redundant helper classes.
7. **Zero Silent Failures:** Never write bare `except:` or `except Exception: pass`. Catch specific exceptions (`PIL.UnidentifiedImageError`, `ValueError`, `MemoryError`), log structured context, and fail closed (quarantine/reject).
8. **Deterministic & Reproducible:** Seed `random`, `numpy`, and `torch` in one 6-line helper (`seed_everything(42)`). Keep all hyperparameters and thresholds in a single tiny `config.py` dataclass—no scattered magic numbers, and no bloated YAML/Hydra frameworks unless strictly needed.
9. **Formatting & Linting (Automated Ergonomics):** Run `ruff check --fix . && ruff format .` before every commit. Every public function must have Python 3.10+ type hints (`list[float]`, `Path | None`) and a concise 1-line docstring explaining *why/what*, not restating variable names.

### 2.2 Explicit Anti-Patterns (Do NOT Write These)
* **No 600-line Jupyter notebooks** acting as your main codebase. Use notebooks *only* for plotting final evaluation charts from saved CSV/JSON metrics.
* **No copy-pasted training loops** for SRNet, SiaStegNet, and Dual-Stream. Use **one** clean `train.py` (~120 LOC) parameterized by model name.
* **No custom logging wrappers or custom metric classes** when `logging.basicConfig` and `sklearn.metrics` already exist in 3 lines.
* **No unnecessary Docker/Kubernetes YAML sprawl** for the prototype; keep isolation pragmatic (a single lean `Dockerfile` + strict Python resource/pixel guards in Stage 0).

### 2.3 Target Repository Structure (Lean & Modular)
Keep the total custom codebase around **900–1,300 LOC total** across clean, focused files:

```text
stegoguard-aw/
├── pyproject.toml              # Minimal deps + ruff config
├── config.py                   # Single source of truth for thresholds, paths, seeds (~40 LOC)
├── models/
│   ├── baseline_srnet.py       # Modernized SRNet/SiaStegNet from albblgb/Deep-Steganalysis
│   └── dual_stream.py          # Spatial Residual + FFT/DCT Spectral Fusion + OOD head (~110 LOC)
├── stages/
│   ├── s0_preflight.py         # Magic bytes, pixel/size caps, safe decode guard (~65 LOC)
│   ├── s1_structural.py        # EOF trailing bytes, EXIF/PNG chunk Shannon entropy (~110 LOC)
│   ├── s2_detector.py          # Inference, temperature calibration, OOD score, Grad-CAM (~120 LOC)
│   ├── s3_cdr.py               # Active Warden sanitizer + SSIM/PSNR validator (~95 LOC)
│   └── s4_pooled.py            # SQLite/deque sliding-window Mann-Whitney U monitor (~85 LOC)
├── pipeline.py                 # 3-Tier Policy Orchestrator wiring S0 -> S4 (~90 LOC)
├── data/
│   └── build_benchmark.py      # Generates clean + multi-vector stego dataset (~130 LOC)
├── train.py                    # Unified training + multi-QF augmentation + adv training (~140 LOC)
├── evaluate.py                 # Computes all 5 SWE-3 metrics + saves JSON/plots (~150 LOC)
├── app.py                      # Minimal Streamlit/Gradio live viva demo (~110 LOC)
└── tests/
    └── test_security.py        # Pytest suite: bombs, EOF bypass, PSR=0%, policy tiers (~100 LOC)
```

---

## 3. Step-by-Step Project Itinerary & Execution Procedure

Follow these **7 sequential phases**. Do **not** jump to Phase $N+1$ until every acceptance check in Phase $N$ passes.

---

### Phase 0: Environment Hygiene & Baseline Modernization (Day 1)
**Goal:** Establish a clean Python 3.10+ / PyTorch 2.x environment and make `albblgb/Deep-Steganalysis` run cleanly as an isolated baseline module.

#### Procedure
1. Create a fresh virtual environment (`python -m venv .venv`) and install minimal dependencies: `torch`, `torchvision`, `pillow`, `numpy`, `scipy`, `scikit-learn`, `scikit-image`, `pytest`, `ruff`, `streamlit`.
2. Inspect `albblgb/Deep-Steganalysis`. Extract **only** the model architecture file(s) you need (`SRNet` and optionally `SiaStegNet`) into `models/baseline_srnet.py`. Discard unused training boilerplate, old Python 3.8 scripts, and hardcoded paths.
3. Patch any deprecated PyTorch 1.x idioms (e.g., replace `.data` hacks, ensure `torch.amp.autocast("cuda")` / CPU fallback works cleanly, and ensure forward pass accepts arbitrary batch tensor `(B, 3, 256, 256)` or `(B, 1, 256, 256)`).
4. Write `config.py` with all constants (`IMG_SIZE = 256`, `MAX_PIXELS = 25_000_000`, `MAX_BYTES = 20 * 1024 * 1024`, `TAU_LOW = 0.25`, `TAU_HIGH = 0.85`, `ENTROPY_THRESHOLD = 7.5`, `SEED = 42`).

#### Expected Output & Acceptance Criteria
* Running a 5-line smoke test passes a dummy tensor `(2, 3, 256, 256)` through `SRNet` and returns logits of shape `(2, 2)` without warnings.
* `ruff check .` exits with `0` errors.

---

### Phase 1: Multi-Threat Benchmark Dataset Synthesis (Day 2)
**Goal:** Build a reproducible, leak-free dataset that exposes every blind spot of classical steganalysis.

#### Procedure
1. Source **2,000–5,000 clean cover images** (a manageable stratified subset of ALASKA2 or BOSSbase—enough to train fast on a single GPU/Colab without multi-day waits).
2. **Critical Data Hygiene Rule:** Split by **original cover image ID** into `train (70%) / val (15%) / test (15%)` **BEFORE** generating stego pairs. Never let the cover appear in train and its stego twin appear in test.
3. Implement `data/build_benchmark.py` to generate **4 distinct threat categories** from the clean covers:
   * **Vector A — Structural / Container Stego (Test + Eval):** Append encrypted random bytes past JPEG `0xFFD9` / PNG `IEND`, and inject high-entropy blobs into EXIF `UserComment` or PNG `tEXt` chunks.
   * **Vector B — Spatial Pixel Stego (Train + Val + Test):** Embed payloads at multiple embedding rates ($0.1, 0.2, 0.4\text{ bpp}$) using LSB matching ($\pm 1$ embedding) and/or adaptive spatial stego (`S-UNIWARD` / `HILL` if available, or edge-weighted adaptive LSB in ~25 lines of NumPy).
   * **Vector C — Cross-Source / Multi-QF JPEG Stego (Val + Test OOD):** Re-compress covers at unseen Quality Factors ($\text{QF} \in \{70, 82, 95\}$) and apply DCT/JPEG stego (`J-UNIWARD` / `F5` / quantized DCT LSB) to measure Cover-Source Mismatch.
   * **Vector D — Low-Payload Pooled Campaign (Eval Only):** Create 40 sequential images from a single simulated sender carrying ultra-low payloads ($0.02\text{--}0.05\text{ bpp}$) to test Stage 4.
4. Store a clean manifest `manifest.csv` with columns: `path, cover_id, split, label, attack_type, bpp, qf`.

#### Expected Output & Acceptance Criteria
* Zero overlap of `cover_id` across `train`, `val`, and `test` (verified by an automated `assert`).
* Decoder verification script confirms $100\%$ exact payload recovery on generated stego samples prior to CDR.

---

### Phase 2: Stage 0 (Sandboxed Pre-Flight) & Stage 1 (Deterministic Structural Gate) (Day 3)
**Goal:** Eliminate parser DoS/RCE surfaces and catch $100\%$ of structural/container stegomalware in under $10\text{ ms}$ without touching a GPU.

#### Procedure
1. **Build `stages/s0_preflight.py`:**
   * Check file size $\le 20\text{ MB}$ before reading full bytes.
   * Validate magic bytes (`\xff\xd8\xff` for JPEG, `\x89PNG\r\n\x1a\n` for PNG) rather than trusting filename extensions.
   * Configure `Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS`. Open image header lazily (`Image.open`) and verify `width * height <= MAX_PIXELS` *before* calling `.load()`.
   * Return a typed `PreFlightResult(ok: bool, format: str, reason: str | None)`.
2. **Build `stages/s1_structural.py`:**
   * **EOF Trailing-Byte Check:** For JPEG, locate the final `0xFFD9` EOI marker; for PNG, parse chunks sequentially until `IEND` + 4-byte CRC. Flag any trailing bytes $> 0$ (measuring exact byte count and entropy).
   * **Metadata & Ancillary Chunk Entropy Scanner:** Extract JPEG APP1–APP15 segments (EXIF/XMP/ICC) and PNG ancillary chunks (`tEXt`, `zTXt`, `iTXt`, unknown chunks). Compute Shannon entropy:
     $$H(X) = -\sum_{i=0}^{255} p(x_i)\log_2 p(x_i)$$
     Flag segments exceeding size threshold (e.g., $> 4\text{ KB}$) with high entropy ($H > 7.5\text{ bits/byte}$) or embedded executable/archive signatures (`PK\x03\x04`, `MZ`, `#!/`, `powershell`, Base64 blobs).
   * Return `StructuralResult(flagged: bool, severity: str, findings: list[str], latency_ms: float)`.
3. **Run Your First Research Proof:** Evaluate Baseline SRNet vs. Stage 1 on **Vector A (Structural Stego)**. Record that Baseline SRNet detects $0\%$ (blind after RGB decode) while Stage 1 detects $100\%$ in $< 10\text{ ms}$.

#### Expected Output & Acceptance Criteria
* Synthetic decompression bomb (e.g., a crafted high-dimension PNG) is rejected cleanly in Stage 0 with zero memory spike.
* $100\%$ detection rate on Vector A structural attacks with $0\%$ false positives on clean benchmark images.
* Mean Stage 0 + Stage 1 latency $< 10\text{ ms}$ per image.

---

### Phase 3: Stage 2 (Dual-Stream DL Engine, Domain Hardening & OOD Gate) (Days 4–6)
**Goal:** Outperform standalone `SRNet` under Cover-Source Mismatch and quantify uncertainty so unfamiliar images route to silent sanitization instead of false-blocking users.

#### Procedure
1. **Baseline Benchmark First (`train.py --model srnet_baseline`):**
   * Train vanilla `SRNet` on clean + Vector B spatial stego.
   * Evaluate on **both** In-Domain Test (Vector B) and Cross-Source Test (Vector C unseen QF). Save metrics as your baseline row to prove CSM degradation.
2. **Build `models/dual_stream.py` (Keep it lean, ~110 LOC):**
   * **Stream A (Spatial Residual Branch):** `SRNet` (or fixed 30-kernel SRM high-pass filter bank + lightweight residual CNN backbone) producing embedding $z_{\text{spatial}} \in \mathbb{R}^{d_1}$.
   * **Stream B (Spectral / Frequency Branch):** Compute 2D log-magnitude FFT radial spectrum + 8$\times$8 DCT high-frequency energy statistics directly in PyTorch (`torch.fft.fft2`), passed through a compact 3-layer Conv/MLP encoder producing $z_{\text{freq}} \in \mathbb{R}^{d_2}$.
   * **Fusion Head:** Concatenate $[z_{\text{spatial}}, z_{\text{freq}}]$ $\rightarrow$ LayerNorm $\rightarrow$ Linear classifier producing binary logits $y \in \mathbb{R}^2$.
3. **Domain-Shift & Adversarial Hardening in `train.py`:**
   * Apply **multi-pipeline augmentation** during training: random D4 dihedral flips/rotations (which preserve spatial stego statistics cleanly—**never** use random crops/resizes that destroy ground-truth stego labels!), plus training mixtures across multiple QFs.
   * Add **paired-batch training** (ensure each cover and its stego counterpart sit in the same mini-batch so BatchNorm focuses on stego residuals rather than image content).
   * Add lightweight **adversarial training (FGSM/PGD surrogate step, $\epsilon = 1/255$)** for the final 25% of epochs to harden decision boundaries against gradient evasion.
4. **Calibration & OOD Gating in `stages/s2_detector.py`:**
   * Fit a single scalar **Temperature parameter $T$** on the validation set (minimizing NLL in ~15 lines of PyTorch) so probabilities are well-calibrated:
     $$P(\text{stego} \mid x) = \text{softmax}\!\left(\frac{f(x)}{T}\right)_1$$
   * Compute **Energy-Based OOD Score** (zero extra training required, 2 lines of code):
     $$E(x) = -T \log \sum_{c \in \{0,1\}} \exp\!\left(\frac{f_c(x)}{T}\right)$$
     Set the OOD threshold $\tau_{\text{OOD}}$ at the 95th percentile of in-distribution validation energies.
   * Implement a 15-line **Residual Attribution / Grad-CAM** helper (only invoked on Tier 3 high-confidence alerts for SOC explainability).

#### Expected Output & Acceptance Criteria
* Dual-Stream model matches or beats Baseline SRNet in-domain and significantly improves **Cross-Source (Vector C) Weighted AUC** and **$\text{TPR @ FPR} = 0.1\%$**.
* Temperature calibration reduces Expected Calibration Error (ECE).
* OOD score reliably flags out-of-distribution/heavily compressed unseen images so they route to Tier 2 instead of causing Tier 3 false blocks.

---

### Phase 4: Stage 3 (Active Warden Image CDR & Red-Team Evasion Proof) (Days 7–8)
**Goal:** Build the Active Warden sanitizer that neutralizes hidden payloads (including adversarial and unseen stego) while keeping images visually indistinguishable.

#### Procedure
1. **Build `stages/s3_cdr.py` (Minimal & Deterministic, ~95 LOC):**
   * **Step 1 (Container Scrubbing):** Decode raw pixel array safely into a fresh canvas, discarding $100\%$ of EXIF, XMP, ICC profiles, PNG comments, and trailing bytes.
   * **Step 2 (Perceptually Lossless Pixel/Frequency Sanitization):** Provide two selectable intensity profiles:
     * *Light CDR (Tier 1 Clean):* Lossless metadata/chunk strip only.
     * *Active CDR (Tier 2 Suspicious/OOD/Untrusted):* Micro-rescaling ($98\% \rightarrow 100\%$ via Lanczos resampling) + mild controlled spatial/DCT re-quantization (e.g., JPEG re-encode at $\text{QF} = 92$ or lightweight Gaussian/bilateral micro-denoising $\sigma = 0.4$).
   * **Step 3 (Automated Fidelity Guard):** Compute **SSIM** and **PSNR** (`skimage.metrics`) between original and sanitized pixel arrays to verify visual integrity:
     $$\text{SSIM} > 0.97 \quad \text{and} \quad \text{PSNR} > 36\text{ dB}$$
2. **Execute Red-Team Evasion Experiment (in `evaluate.py`):**
   * Generate **Adversarial Stego** samples (e.g., PGD-perturbed stego or shifted embedding costs) designed specifically to flip Stage 2's prediction to `Clean`.
   * Pass all 4 threat vectors (Structural, Spatial LSB, JPEG DCT, and Adversarial Stego) through Stage 3 Active CDR.
   * Attempt to extract the hidden payload from every sanitized image and measure **Payload Survival Rate (PSR)** and **Bit Error Rate (BER)** (where $\text{BER} \approx 50\%$ means total cryptographic destruction of the payload).

#### Expected Output & Acceptance Criteria
* **Payload Survival Rate (PSR) $\approx 0\%$** across Structural, Spatial LSB, DCT, and Adversarial Stego after Stage 3 Active CDR.
* Mean visual quality across test set satisfies **$\text{SSIM} > 0.97$** and **$\text{PSNR} > 36\text{ dB}$**.
* End-to-end Stage 3 latency $< 120\text{ ms}$ per image.

---

### Phase 5: Stage 4 (Async Pooled Monitor) & 3-Tier Policy Orchestrator (Day 9)
**Goal:** Catch ultra-low-payload split C2/exfiltration campaigns and wire all stages into one clean, testable security engine.

#### Procedure
1. **Build `stages/s4_pooled.py` (~85 LOC):**
   * Maintain a lightweight sliding window (in-memory `collections.deque` or SQLite table) storing `(timestamp, sender_id, calibrated_score)`.
   * Once a sender accumulates $N \ge 20$ images within the window, run a one-sided **Mann–Whitney U test** (`scipy.stats.mannwhitneyu`) comparing that sender's score distribution against the stored clean organization baseline scores.
   * If $p\text{-value} < 0.01$ and median shift $> \delta$, emit a `COVERT_CHANNEL_ALERT` for the SOC.
2. **Build `pipeline.py` (~90 LOC):**
   * Expose a single clean entry point: `inspect_image(raw_bytes: bytes, sender_id: str) -> InspectionReport`.
   * Enforce the strict 3-Tier Policy Matrix:
     * **Tier 3 (BLOCK & QUARANTINE):** Stage 0 fail, Stage 1 malicious flag, OR (`score >= TAU_HIGH` AND `in_distribution`). Save raw bytes to `quarantine/`, generate Grad-CAM heatmap, return block verdict.
     * **Tier 2 (ACTIVE CDR SANITIZE):** (`TAU_LOW <= score < TAU_HIGH`) OR `is_ood == True`. Archive raw original silently, run Stage 3 Active CDR, return sanitized bytes + SSIM/PSNR metrics.
     * **Tier 1 (CLEAN ALLOW):** `score < TAU_LOW` AND `in_distribution`. Strip metadata losslessly, return clean bytes.
   * Always log calibrated score to Stage 4 asynchronously (non-blocking).

#### Expected Output & Acceptance Criteria
* Running the **Vector D (40 low-bpp images)** stream through `pipeline.py` triggers **0** single-image Tier 3 false blocks, yet Stage 4 raises a statistically significant (`p < 0.01`) **Covert Channel Alert**.
* Clean sender stream of 40 benign images triggers **0** Stage 4 alerts.
* All unit & security tests in `tests/test_security.py` pass (`pytest -q`).

---

### Phase 6: Benchmarking, Minimal Live Demo & Viva Artifacts (Days 10–11)
**Goal:** Produce irrefutable quantitative evidence and a 60-second live interactive demo for faculty evaluation.

#### Procedure
1. **Run `evaluate.py`:** Automatically generate a single `results/benchmark_report.json` and 3 publication-ready plots:
   * **Plot 1:** ROC Curve (log-scale FPR down to $0.1\%$) comparing *Baseline SRNet* vs. *Dual-Stream Hardened* on In-Domain and Cross-Source sets.
   * **Plot 2:** Security Efficacy Bar Chart showing *Before CDR vs. After Stage 3 Active CDR* Payload Survival Rate ($\text{PSR}$) alongside mean $\text{SSIM}$.
   * **Plot 3:** Stage 4 Pooled Distribution Shift (Clean Sender vs. Low-bpp Exfiltrating Sender score histograms + $p$-value).
2. **Build `app.py` (Minimal Streamlit Demo, ~110 LOC):**
   * Single clean screen with 2 tabs:
     * **Tab 1 — Live Gateway Inspector:** Upload an image (or click 1-click preset buttons: *Clean*, *EOF Malware*, *LSB Stego*, *Adversarial Stego*) $\rightarrow$ Display Tier badge (Green / Amber / Red), Stage 1 structural findings, Stage 2 calibrated probability + OOD status + residual heatmap, Stage 3 sanitized image + SSIM/PSNR, and a live **"Run Stego Decoder on Output"** button proving payload extraction fails on the sanitized image.
     * **Tab 2 — Pooled C2 Simulator:** Click "Simulate 40-image 0.03 bpp Exfiltration" $\rightarrow$ watch the live sender distribution shift and trigger Stage 4 SOC alert.

#### Expected Output & Acceptance Criteria
* Full live demo runs smoothly locally in under 2 seconds per click with zero tracebacks.
* All numbers in your PPT/Report come directly from `results/benchmark_report.json`.

---

## 4. Quantitative Acceptance Matrix (Definition of "Done")

| Dimension | Metric | Baseline (`SRNet` Only) | StegoGuard-AW Target |
| :--- | :--- | :--- | :--- |
| **Container / Structural Stego** | Detection Rate (Vector A) | $0\%$ (blind after decode) | **$100\%$** (Stage 1, $< 10\text{ ms}$) |
| **In-Domain Spatial Detection** | $\text{TPR @ FPR} = 0.1\%$ / Weighted AUC | Baseline Reference | **$\ge$ Baseline** |
| **Cross-Source Robustness (CSM)** | Unseen-QF Weighted AUC | Sharp Degradation | **$+8\%$ to $+15\%$ AUC Gain** |
| **Adversarial & Zero-Day Defense** | Payload Survival Rate ($\text{PSR}$) Post-CDR | High Evasion Risk | **$\approx 0\%$ ($\text{BER} \approx 50\%$)** |
| **Visual Fidelity** | Mean $\text{SSIM}$ / $\text{PSNR}$ | N/A | **$\text{SSIM} > 0.97$, $\text{PSNR} > 36\text{ dB}$** |
| **Low-bpp Split Exfiltration** | 40-Image Pooled Detection ($0.03\text{ bpp}$) | Missed ($0\%$) | **Detected ($p < 0.01$)** |
| **Operational Latency** | p95 End-to-End Inference + CDR | Model-only | **$< 200\text{ ms}$ (GPU)** |
| **Code Ergonomics** | Total Custom LOC & Lint | Unstructured scripts | **$< 1,400$ LOC, 0 Ruff errors, 100% pytest pass** |

---

## 5. Mandatory Coding Prompt Contract (For Team & AI Assistants)

Whenever you write code or ask an AI assistant to generate a module for this repository, enforce this exact contract:

> **Engineering Contract:**
> 1. Write the **minimum lines of clean, idiomatic Python 3.10+ code** needed to satisfy the exact specification—zero boilerplate, zero unused abstractions, zero dead code.
> 2. Keep every file under **180 LOC** and every function under **35 LOC** with max nesting depth of **2** (use early-return guard clauses).
> 3. Use strict type hints, `@dataclass(frozen=True, slots=True)` for return contracts, `pathlib.Path`, and vectorized `numpy`/`torch` ops (no pixel loops).
> 4. Fail closed on untrusted image inputs; never silently swallow exceptions.
> 5. Every module must include a minimal `pytest` unit test proving both the happy path and the security/bypass edge case.