<div align="center">

# TruthLens - Multi-Modal Deepfake & Forensic Platform

**Detects AI-generated images, audio, and text with Grad-CAM heatmaps, 2D DCT spectra, and tamper-evident HMAC-SHA256 signed PDF audit trails**

![PyTorch](https://img.shields.io/badge/PyTorch-Forensics-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-Web%20Platform-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-ZeroGPU-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white)

</div>

---

![TruthLens System Architecture](TruthLens.jpg)

> **Live Deployments:**
> * **Interactive Web Platform (Vercel):** [truthlens-forensic.vercel.app](https://truthlens-forensic.vercel.app/)
> * **ZeroGPU Model Space (Hugging Face):** [shashank17singh/TruthLens](https://huggingface.co/spaces/shashank17singh/TruthLens)
>
> **Guest access:** Select **Instant Demo** on the live site; no shared account credentials are required.

---

## Verified scope and validation

- **Functional / data scope:** The [model registry](backend/models.yaml) specifies **3 detection modalities** (image, audio and text), with version-specific evaluation artifacts.
- **Recorded performance:** The configured image model v2.0.0 records **0.9809 ROC-AUC on 9,910 GenImage test images** and **0.9055 on 10,500 samples including unseen BigGAN** ([metrics](ml/eval/results/image/image-convnext_tiny-freq-robust-2.0.0/metrics.json.gz)). The configured wav2vec2 v1.0.0 records **0.9599 ROC-AUC on 61,406 evaluation clips including unseen attack types** ([metrics](ml/eval/results/audio/audio-wav2vec2-wave-robust-1.0.0/metrics.json)). The configured text ensemble v1.1.0 recorded **0.9932 ROC-AUC on 3,999 MAGE test samples** in offline evaluation ([metrics](ml/eval/results/text/ellipse/metrics.json.gz)).
- **Automated validation:** 38 backend tests passed (2 skipped) and 14 frontend tests passed ([GitHub Actions run, 2026-12-20](https://github.com/Shashank17singh/TruthLens/actions/runs/50665100100), commit `33d05ea`). No measured statement or branch coverage percentage was verified.
- **Measurement limits:** These are model- and split-specific offline scores. Performance falls on out-of-distribution inputs; scores alone do not prove manipulation or authorship. The text decision threshold used by the application differs from the evaluation threshold. No production latency/capacity claim is made.

## Overview

Detectors that score well in isolated benchmarks often fail when exposed to unseen generation tools or aggressive social media compression. TruthLens addresses this generalization gap through multi-modal dual-branch architectures, frequency-domain artifact analysis, leak-free dataset split verification, and cryptographic report signing.

* **Vision Forensics:** Dual-branch ConvNeXt and EfficientNet backbones fused with 2D Discrete Cosine Transform (DCT) radial frequency analysis to detect upsampling checkerboard patterns and GAN/diffusion synthesis artifacts.
* **Acoustic Forensics:** Linear Frequency Cepstral Coefficients (LFCC) combined with Light-CNN (LCNN) architectures evaluated on ASVspoof 2019 LA for synthetic and converted speech.
* **Linguistic Forensics:** Logistic-regression ensemble over a fine-tuned RoBERTa classifier and GPT-2 statistics: token perplexity, burstiness, GLTR ranks, entropy and a Binoculars score.
* **Audit Trail Integrity:** Automated generation of tamper-evident forensic PDF dossiers cryptographically signed with HMAC-SHA256 and embedded with dynamic QR codes for independent public verification.

Inference supports CPU deployment via ONNX Runtime and GPU acceleration via PyTorch on Hugging Face ZeroGPU.

---

## Architecture Overview

```mermaid
graph TD
    subgraph "Data Pipeline & Integrity"
    A[Public Datasets] -->|Checksum Verified| B(Dataset Adapters)
    B --> C{Preprocess & Face Crop}
    C --> D{Leak-Free Split Engine}
    D --> E[Manifests and Data Cards]
    end

    subgraph "Multi-Modal Inference Core"
    E --> F(RGB Spatial Backbone)
    E --> G(DCT Frequency Branch)
    F --> H{Late Fusion}
    G --> H
    H --> I[Temperature Calibration]
    I --> J[ONNX Export]

    E --> N(LFCC Audio Front-End)
    N --> O(wav2vec 2.0 Voice Classifier)
    O --> P[Sliding Window Aggregator]

    E --> Q(Token Perplexity & Burstiness)
    E --> R(GLTR Rank Distribution)
    Q --> S{Calibrated Ensemble}
    R --> S
    S --> T[Sentence Attribution]
    end

    subgraph "Production Services & Clients"
    J --> L[FastAPI Async Gateway]
    P --> L
    T --> L
    L --> U[(Celery Task Queue & Redis)]
    L --> V[HMAC-SHA256 Signed PDF Engine]
    L --> W[React 18 Cyber Forensics UI]
    L --> X[Chrome Extension Manifest V3]
    end

    classDef io fill:#f9f0ff,stroke:#8a2be2,stroke-width:2px,color:#000;
    classDef core fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
    classDef logic fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000;

    class A,E,J,P,T io;
    class B,F,G,I,N,O,Q,R,L,V core;
    class C,D,H,S,U,W,X logic;
```

---

## Features

| Feature | Technical Implementation |
| :--- | :--- |
| **Dual-Branch Vision** | Fuses spatial RGB representations with DCT frequency representations computed directly in the tensor graph to capture grid artifacts |
| **Explainable Heatmaps** | Grad-CAM, Grad-CAM++, and ViT attention rollout with automatic bounding-box facial landmark localization |
| **Leak-Free Partitioning** | Automated verification engine guarantees complete identity, speaker, and prompt isolation across train, validation, and test splits |
| **Unseen Generator Benchmarking** | Rigorous evaluation holding out entire model families (e.g., LLaMA, Midjourney, Stable Diffusion) from training |
| **Calibrated Confidence** | Post-hoc temperature and vector scaling producing verifiable Bayesian reliability diagrams |
| **Tamper-Evident Dossiers** | Asynchronous generation of multi-page PDF audit reports with embedded cryptographic HMAC-SHA256 signatures and QR verification |
| **Client Ecosystem** | Production-ready React 18 single-page application with dark theme, real-time WebSocket progress, and Chrome Manifest V3 extension |

---

## Benchmarks & Measured Results

### 1. CPU Inference Latency (ONNX Runtime)

Tested on single-thread Intel Core i5-10210U at 224x224 input resolution. All ONNX exports verified against native PyTorch tensors within 2.3e-5 tolerance:

| Architecture | Model Size | Spatial RGB Latency | Dual-Branch (RGB + DCT) |
| :--- | :--- | :--- | :--- |
| **EfficientNet-B0** | 18 MB | 27 ms | 45 ms |
| **ConvNeXt-Tiny** | 114 MB | 179 ms | 177 ms |
| **ViT-B/16** | 346 MB | 480 ms | 553 ms |

### 2. Detection Results

Only results from real training runs are listed. All models were trained on a Kaggle T4 GPU.

| Model | Test set | Samples | AUC (95% interval) | At the threshold |
| :--- | :--- | :--- | :--- | :--- |
| **Text: statistics + RoBERTa, 1.1.0 with learner essays** (served) | MAGE test | 3,999 | 0.993 (0.991 to 0.995) | 96.8% accuracy |
| | MAGE, unseen LLaMA generators | 1,999 AI | n/a, AI texts only | 87.8% detected |
| | HC3, excluding rows that overlap MAGE | 2,000 | 0.989 (0.984 to 0.994) | 95.1% accuracy |
| | ChatGPT Detector Bias | 831 | 0.848 (0.822 to 0.873) | 51.7% of TOEFL essays by non-native writers flagged as AI |
| **Text: statistics + RoBERTa, 1.0.0** | MAGE test | 3,999 | 0.997 (0.997 to 0.998) | 97.6% accuracy |
| | MAGE, unseen LLaMA generators | 1,999 AI | n/a, AI texts only | 90.1% detected |
| | HC3, excluding rows that overlap MAGE | 2,000 | 0.997 (0.995 to 0.998) | 94.2% accuracy |
| | ChatGPT Detector Bias | 831 | 0.794 (0.761 to 0.825) | 61.8% of TOEFL essays by non-native writers flagged as AI |
| **Text: statistics only** | MAGE test | 3,999 | 0.782 (0.767 to 0.797) | 72.1% accuracy |
| **Image: ConvNeXt-Tiny + DCT branch** (served) | GenImage test split, seven generators | 9,910 | 0.981 (0.978 to 0.983) | 93.5% accuracy; 91.1% of Midjourney images detected |
| | GenImage BigGAN, a generator never seen in training | 6,000 AI, 4,500 real | 0.906 (0.900 to 0.911) | 52.0% of BigGAN images detected |
| **Image: same model, Midjourney held out** | GenImage Midjourney and BigGAN, never seen in training | 12,000 AI, 4,500 real | 0.861 (0.855 to 0.867) | 45.5% of Midjourney and 68.3% of BigGAN images detected |
| **Image: served model, outside test** | AI versions of Shutterstock photos and the originals, never seen in training | 10,000 | 0.837 (0.828 to 0.844) | 69.9% of AI images detected; 17.7% of real photos flagged |
| **Audio: LCNN + LFCC** (not served) | ASVspoof 2019 LA evaluation, attacks A16 and A19 (same algorithms as training attacks A04 and A06) | 17,182 | 0.992 (0.988 to 0.995) | EER 4.3%, min t-DCF 0.135 |
| | ASVspoof 2019 LA evaluation, 11 attacks never seen in training | 61,406 | 0.926 (0.915 to 0.937) | EER 15.2%; 65.3% of spoofed clips detected |
| **Audio: wav2vec 2.0** (served) | ASVspoof 2019 LA evaluation, attacks A16 and A19 | 17,182 | 0.999 (0.998 to 0.999) | EER 1.4%, min t-DCF 0.041 |
| | ASVspoof 2019 LA evaluation, 11 unseen attacks | 61,406 | 0.960 (0.955 to 0.965) | EER 9.8% |
| **Audio: WavLM** (not served) | ASVspoof 2019 LA evaluation, attacks A16 and A19 | 17,182 | 0.931 (0.923 to 0.938) | EER 12.5%, min t-DCF 0.316 |
| | ASVspoof 2019 LA evaluation, 11 unseen attacks | 61,406 | 0.954 (0.949 to 0.959) | EER 10.7% |

Text 1.1.0, the served text model, refits the meta-classifier with 2,682 essays by English learners from the ELLIPSE corpus (CC BY 4.0). No TOEFL essay is used for training. It lowers TOEFL false positives from 61.8% to 51.7%, so the bias is reduced, not removed. Fine-tuning RoBERTa itself on the same essays (1.2.0) detected more AI text, but it flagged 21.4% of native college essays, so it is not served. Against paraphrasing, 1.1.0 still detects 85.7% of AI texts. Under 100 words the score is unreliable: at 50 words it flags 62.0% of human texts. Below 100 words the detector therefore gives no verdict. Details are in [ml/text/README.md](ml/text/README.md).

The served image model used 5,000 AI images and 5,000 ImageNet photos from each of six GenImage generators (ADM, Stable Diffusion 1.4 and 1.5, GLIDE, Wukong, VQDM) plus 6,000 Midjourney images, split 70/15/15 into train, validation and test. At the threshold it flags 6.1% of real test photos as AI. The same setup with Midjourney held out catches only 45.5% of Midjourney images, so the detector does not carry over well to generators it has not seen. On Shutterstock photos from outside its training data it flags 17.7% of real photos. A follow-up model that also trained on a Kaggle set of Stable Diffusion, Midjourney and DALL-E images improved on that set's own test split (AUC 0.714 to 0.964) but not on Shutterstock (0.818), so it was not deployed. An earlier model trained on ADM alone scored 0.9985 on ADM and 0.901 on BigGAN. A grid on that ADM data trained EfficientNet-B0, ConvNeXt-Tiny and ViT-B/16 with and without the DCT branch: all score at least 0.998 on ADM, and on unseen BigGAN they range from 0.901 to 0.980. Repeated runs of the same configuration vary by up to 0.06 on BigGAN, so that ranking is not reliable. Audio scores are the mean over 4-second windows. Per-attack EER on unseen attacks ranges from 0.0% (A09) to 34.6% (A10). wav2vec 2.0 has the lowest EER on both splits, so it is the one served, even though at 379 MB it is far slower than the 2.2 MB LCNN: a 30-second clip took 14.6 s on four CPU threads of the development laptop. Its ONNX export matches PyTorch to within 1e-6. Full tables are in [ml/text/README.md](ml/text/README.md), [ml/image/README.md](ml/image/README.md) and [ml/eval/results/audio/](ml/eval/results/audio/).

---

## Technology Stack

| Domain | Technologies |
| :--- | :--- |
| **Machine Learning** | Python 3.11, PyTorch, Torchvision, ONNX Runtime, timm, Transformers, Albumentations, Librosa, Scikit-learn |
| **Backend & APIs** | FastAPI, Uvicorn, Celery, Redis, SQLAlchemy, Pydantic v2, SQLite / PostgreSQL |
| **Storage & Security** | MinIO (S3-compatible), HMAC-SHA256, PyJWT, Passlib, WeasyPrint, ReportLab |
| **Frontend Web App** | React 18, TypeScript, Vite, Tailwind CSS, Lucide React, WaveSurfer.js, Vitest |
| **Browser Extension** | Chrome Manifest V3, TypeScript, Shadow DOM Injection |
| **Testing & Linting** | pytest, ruff, Vitest |
| **Deployment** | Vercel (Edge Frontend), Hugging Face Spaces (ZeroGPU A10G), Docker Compose |

---

## Project Structure

```
TruthLens/
├── backend/                  # FastAPI asynchronous server & Celery task worker
│   ├── app/
│   │   ├── api/              # REST & WebSocket route handlers (analyze, reports, verify)
│   │   ├── core/             # Configuration, security, JWT, rate limiting
│   │   ├── db/               # SQLAlchemy ORM models, SQLite / PostgreSQL session
│   │   ├── inference/        # Image (Grad-CAM, DCT), audio (wav2vec 2.0), and text pipelines
│   │   ├── reports/          # Cryptographic PDF generation & HMAC verification
│   │   ├── storage/          # MinIO S3 & local filesystem fallback managers
│   │   └── worker/           # Celery asynchronous task definitions
│   └── tests/                # Pytest backend validation suite
├── frontend/                 # React 18 single-page application
│   ├── src/
│   │   ├── api/              # Strongly typed API client & hooks
│   │   ├── components/       # Visual gauges, spectrograms, modals, dropzones
│   │   ├── context/          # Auth and theme state providers
│   │   └── pages/            # Landing, analyze, result, history, verify, api-keys
│   └── vercel.json           # Client routing configuration
├── extension/                # Google Chrome Extension (Manifest V3)
│   ├── src/                  # Background service worker, content scripts, popup UI
│   └── manifest.json         # Extension permissions & declarative content scripts
├── ml/                       # Machine learning research and pipelines
│   ├── common/               # Checksum verifiers, leak-free splitters, data cards
│   ├── image/                # ConvNeXt, EfficientNet, ViT, Grad-CAM, DCT frequency
│   ├── audio/                # LCNN, wav2vec 2.0, WavLM, ASVspoof scoring
│   ├── text/                 # Perplexity, burstiness, GLTR, RoBERTa classifiers
│   └── eval/                 # Evaluation results and robustness code
├── notebooks/                # GPU training workflows & ablation experiments
├── paper/                    # Paper with the measured results
│   ├── main.tex              # IEEE-format source
│   └── references.bib        # Citations
├── docs/                     # System documentation, API contracts, database schema
├── app.py                    # ZeroGPU Hugging Face Space entrypoint
├── Dockerfile                # Multi-stage production container
└── pyproject.toml            # Workspace configuration
```

---

## Setup and Installation

### Prerequisites

- Python 3.11+
- Node.js 18+ and pnpm
- Docker and Docker Compose (Optional, for full local services)

### 1. Clone the repository

```bash
git clone https://github.com/Shashank17singh/TruthLens.git
cd TruthLens
```

### 2. Set Up the Python Environment

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r ml/requirements.txt
```

### 3. Run the Backend API

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive documentation is accessible at `http://localhost:8000/docs`.

### 4. Run the React Web Application

```bash
cd frontend
pnpm install
pnpm dev
```

Starts the Vite development server at `http://localhost:3000`.

### 5. Build the Chrome Extension (Manifest V3)

```bash
cd extension
pnpm install
pnpm build
```

To load in Chrome:
1. Open `chrome://extensions/` in your browser.
2. Enable **Developer mode** in the top-right corner.
3. Click **Load unpacked** and select the `TruthLens/extension/dist/` directory.

### 6. Verify Forensic PDF Reports

```bash
curl -X POST http://localhost:8000/api/v1/verify \
  -F "file=@report.pdf"
```

---

## Running the Tests

Execute backend automated tests:

```bash
pytest backend/tests/ -v
```

Execute frontend test suites:

```bash
cd frontend && pnpm test
```

Run static code analysis:

```bash
ruff check .
```

---

## Deployment

- **Web Application:** Deployed continuously to Vercel at [truth-lens-two-self.vercel.app](https://truth-lens-two-self.vercel.app/).
- **Model Inference Space:** ZeroGPU accelerated deployment hosted on Hugging Face at [shashank17singh/TruthLens](https://huggingface.co/spaces/shashank17singh/TruthLens).
- **Container Orchestration:** Local multi-service staging via Docker Compose (`docker-compose.yml`) running FastAPI, Celery, Redis, and MinIO.

---

## Operational Considerations & Limitations

- **Training Compute Requirements**: Production inference runs on pre-calibrated multi-modal checkpoints; full-scale end-to-end retraining on massive multi-terabyte video datasets (e.g. DFDC) requires distributed multi-GPU clusters.
- **Model Backbone Resources**: Deep representation models (wav2vec2, WavLM, DeBERTa-v3) require accelerated GPU hardware (or quantized CPU backends) for optimal real-time throughput.
- **Forensic Decision Support**: Synthetic media detection produces probabilistic risk indices and multi-angle forensic breakdowns designed to assist human analysts rather than execute autonomous punitive decisions.

---

## Citation

If you build upon or reference TruthLens in academic research:

```bibtex
@article{singh2026truthlens,
  title={TruthLens: Multi-Modal Deepfake Detection and Forensic Attribution with Explainable Artifacts and Tamper-Evident Verification},
  author={Singh, Shashank},
  year={2026}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
