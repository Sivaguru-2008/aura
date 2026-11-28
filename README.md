<div align="center">

# AURA

### Adaptive Uncertainty-Aware Reasoning Assistant
**An offline, safety-first clinical decision-support copilot engineered around calibrated doubt.**

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/Gateway-FastAPI%20%2B%20WebSocket-009688.svg)](aura/gateway/)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20%7C%20Compose%20%7C%20PostgreSQL-2496ED.svg)](docker-compose.yml)
[![Offline](https://img.shields.io/badge/Privacy-100%25_Offline_%C2%B7_Zero_PHI_Egress-2ea44f.svg)](SECURITY.md)
[![Tests](https://img.shields.io/badge/Verification-70%2B_Pytest_Suites-blueviolet.svg)](aura/tests/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

<br/>

Most medical AI forces a label even when it is guessing. AURA's core product is **calibrated doubt** — quantifying epistemic uncertainty, guaranteeing coverage with class-conditional conformal prediction sets, recommending the highest-value next diagnostic test, and refusing to guess on out-of-distribution inputs.

**Fully Offline · Zero Cloud Dependencies · No API Keys · DICOM + NIfTI + Standard Imaging**

<br/>

![AURA landing](media/landing.png)

</div>

---

## Table of Contents

- [Why AURA](#why-aura)
- [Core Capabilities](#core-capabilities)
- [System Architecture](#system-architecture)
- [Quick Start](#quick-start)
  - [Local Setup (60 Seconds)](#local-setup-60-seconds)
  - [Docker & Hospital-IT Deployment](#docker--hospital-it-deployment)
- [CLI Reference](#cli-reference)
- [Configuration & Security](#configuration--security)
- [Testing & Verification](#testing--verification)
- [Serving Backend & Benchmark Summary](#serving-backend--benchmark-summary)
- [Repository Layout](#repository-layout)
- [Contributing, Security & License](#contributing-security--license)

---

## Why AURA

Standard clinical classifiers ship a perception backbone that outputs raw softmax probabilities — often miscalibrated, silent on out-of-distribution inputs, and disconnected from clinical workflow decisions.

| Conventional Medical AI | What AURA Ships Instead |
|---|---|
| Raw softmax confidence (`0.83`) that rarely matches true probability | **Temperature-scaled + Platt-calibrated** posteriors with measured ECE |
| Single forced class label with no coverage guarantee | **Mondrian (class-conditional) conformal prediction sets** + online **Adaptive Conformal Inference (ACI)** |
| Hallucinates a diagnosis on corrupted or wrong-modality scans | **Structural vision gate + Energy-score OOD guard + explicit abstention policy** |
| Standalone heatmap disconnected from the report text | **Multi-method explainability** (Grad-CAM++, IG, SmoothGrad, Occlusion, SHAP, counterfactuals) + **evidence-grounded reports** |
| Stops at a label with no action guidance | **Missing-evidence recommender** ranking next diagnostic tests by Expected Information Gain per unit cost & risk |
| Cloud APIs with PHI egress & external dependencies | **100% offline** local or on-prem Docker deployment (SQLite or PostgreSQL, built-in DICOM receiver) |

---

## Core Capabilities

- **Multi-Modal Plug-in Router (`aura/backend/`):** Routes incoming studies (PNG/JPG, DICOM, NIfTI, NRRD) through an allowlisted intake stage to dedicated modality engines:
  - **AURA Thorax:** Fine-tuned DenseNet-121 chest radiograph engine (7 calibrated radiographic findings + 1,024-d embeddings, 6 acuity classes).
  - **AURA NeuroMind:** Multi-task 3D BraTS brain MRI engine (`AURA_SKIP_BRAIN=1` available for lightweight chest-only builds).
- **Calibrated Doubt & Safety Engine (`aura/services/safety/`):**
  - Per-model temperature scaling on dedicated calibration splits.
  - Class-conditional **Mondrian conformal sets** with online **Adaptive Conformal Inference (ACI)** driven by clinician feedback.
  - **Energy-based OOD detection**, **Wasserstein Conflict Guard** (auto-fallback when fusion backends diverge), and explicit abstention.
- **Clinical Reasoning & Missing-Evidence Engine (`aura/services/reasoning/`, `aura/services/recommend/`):**
  - Combines image evidence with structured labs/symptoms (e.g., BNP, fever) via guideline-derived log-likelihood ratios.
  - Ranks next diagnostic steps by **Expected Information Gain (EIG) per unit cost and risk**.
- **Full-Resolution Explainability & Grounded Reporting (`aura/services/explain/`, `aura/services/report/`):**
  - Grad-CAM++, Integrated Gradients, SmoothGrad, model-agnostic Occlusion, feature attribution, and live counterfactuals.
  - Every report sentence traces back to specific evidence nodes; 1,024-d embeddings power similar-case retrieval (`aura/services/memory/`).
- **Production Operations & Audit Trail:**
  - FastAPI gateway + WebSocket streaming + zero-dependency clinical web console (`aura/apps/web/`).
  - Built-in DICOM receiver (port `11112`), token auth with session cookies, site-ID database pinning, preflight health checks, and tamper-evident audit verification (`audit-verify`).

---

## System Architecture

```
                     [ Upload: PNG / JPG / DICOM / NIfTI ]
                                       │
                                       ▼
               ┌──────────────────────────────────────────────┐
               │   Modality Router & Intake (aura/backend/)   │
               │   allowlist · size cap · structural QC gate  │
               └──────────────────────┬───────────────────────┘
                       ┌──────────────┴──────────────┐
                       ▼                             ▼
              AURA Thorax Engine           AURA NeuroMind Engine
            (DenseNet-121, 224×224)       (3D BraTS Multi-Task MRI)
                       │                             │
                       ▼                             │
          Evidence Encoder (x ∈ [0,1]^8)             │
                       │                             │
                       ▼                             │
       Fusion Engine (Classical PoE default;         │
        optional VQC + Wasserstein Conflict Guard)   │
                       │                             │
                       ▼                             │
         Clinical Reasoner (Labs / Symptoms → LLR)   │
                       │                             │
                       ▼                             │
     Safety & Calibration (Temperature · Mondrian    │
         Conformal · Online ACI · Energy OOD)        │
                       │                             │
         ┌─────────────┼─────────────┐               │
         ▼             ▼             ▼               │
   Explainability   Missing-      Grounded ◄─────────┘
   (Grad-CAM++,    Evidence       Report &
    IG, SHAP, CF)  Recommender   Case Memory
                   (EIG / cost)      │
                                     ▼
                       Clinician Accept / Edit / Reject
                                     │
                                     ▼
                    Online ACI Update & Audit Ledger
```

![AURA console](media/console.png)

---

## Quick Start

### Local Setup (60 Seconds)

Pre-trained weights and calibration artifacts ship directly in `aura/artifacts/`. No external API keys or internet access are required at runtime.

```bash
# 1. Clone the repository
git clone https://github.com/Sivaguru-2008/aura.git
cd aura

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Launch the FastAPI gateway & clinical web console
python -m aura.aura_cli serve
```

Open **http://localhost:8000** (or `/app` for the interactive clinical console) and upload a chest X-ray or brain MRI study.

### Docker & Hospital-IT Deployment

AURA ships with a production `Dockerfile` and Compose v2 stack supporting SQLite (default) or PostgreSQL 16, a DICOM listener (`11112`), strict preflight checks, and token-based access control.

```bash
# Generate an access token and save it in .env
python -c "import secrets; print('AURA_AUTH_TOKEN=' + secrets.token_urlsafe(32))" > .env

# Start with SQLite persistence (named volume: aura-state)
docker compose up -d --build

# Or start with PostgreSQL 16
docker compose --profile postgres up -d --build

# Run deployment preflight diagnostics
docker compose run --rm aura preflight

# Follow logs
docker compose logs -f aura
```

> For lightweight chest-only builds without the 86 MB 3D brain checkpoint, set `AURA_SKIP_BRAIN=1`. See `docs/HOSPITAL_IT_INSTALL.md` before deploying on a clinical network.

---

## CLI Reference

All workflows are exposed through `python -m aura.aura_cli`:

| Command | Description | Example |
|---|---|---|
| `serve` | Start FastAPI gateway, WebSocket server, and web console | `python -m aura.aura_cli serve` |
| `predict` | Run single-study inference, calibration, conformal set, and report | `python -m aura.aura_cli predict --image aura/sample.jpg --out out/` |
| `explain` | Generate Grad-CAM++, IG, SmoothGrad, and attribution overlays | `python -m aura.aura_cli explain --image aura/sample.jpg --no-scorecam` |
| `agent` | Run iterative missing-evidence acquisition loop until confidence/entropy target | `python -m aura.aura_cli agent --image aura/sample.jpg --confidence 0.85 --max-tests 3` |
| `evaluate` | Evaluate calibrated accuracy, NLL, ECE, and bootstrapped AUROC | `python -m aura.aura_cli evaluate --bootstrap 1000 --calibrate` |
| `calibrate` | Fit temperature scaling and conformal quantiles on calibration split | `python -m aura.aura_cli calibrate` |
| `bench` | Benchmark classical vs quantum fusion backends | `python -m aura.aura_cli bench` |
| `audit-verify` | Verify integrity of the clinician feedback & decision audit ledger | `python -m aura.aura_cli audit-verify --limit 50` |
| `migrate` | Run or inspect SQLite/PostgreSQL schema migrations | `python -m aura.aura_cli migrate upgrade` |
| `demo` | Launch interactive console demonstration | `python -m aura.aura_cli demo` |

---

## Configuration & Security

Key environment variables (see `.env.example` and `docker-compose.yml`):

| Variable | Default | Purpose |
|---|---|---|
| `AURA_AUTH_TOKEN` | *(empty — loopback only)* | Shared secret for API (`x-aura-token`) and browser session login |
| `AURA_ALLOW_OPEN_ACCESS` | `0` | Set `1` only on isolated demo networks; preflight warns on boot |
| `AURA_PREFLIGHT` | `strict` | `strict` (halt on failed check), `warn`, or `skip` |
| `AURA_ALLOW_FALLBACK_VISION` | `0` | Prevents silent fallback to dummy vision weights if model load fails |
| `AURA_FUSION_BACKEND` | `classical` | Serves calibrated Classical PoE by default (`quantum` opt-in for benchmarks) |
| `AURA_DB_PATH` / `AURA_DATABASE_URL` | `/var/lib/aura/aura.db` | Persistent SQLite path or PostgreSQL connection URI |
| `AURA_SITE_ID` | *(unset)* | Pins database to a specific hospital/site ID to prevent cross-site mixups |
| `AURA_RATE_LIMIT_RPM` | `0` | Optional per-principal requests-per-minute cap |
| `AURA_SKIP_BRAIN` | `0` | Skip loading 3D BraTS checkpoint for chest-only deployments |

Health check endpoint: `GET /v1/health` (returns HTTP 200 when models, calibration files, and database are ready).

---

## Testing & Verification

AURA enforces automated testing across contracts, calibration math, conformal coverage, and numerical reproducibility:

```bash
# 1. Automated test suite (70+ pytest modules: conformal sets, DeLong, contracts, gateway)
pytest aura/tests/ -q

# 2. Fast artifact & numerical drift verification (<20s)
python reproduce_paper.py

# 3. Statistical significance & calibration audit (DeLong, McNemar, bootstrap CIs)
python audit_all.py
```

---

## Serving Backend & Benchmark Summary

AURA ships with an **open, falsifiable benchmarking harness** comparing its classical Product-of-Experts (PoE), Logistic Regression, Gated Head, and optional 8-qubit Variational Quantum Circuit (VQC) fusion backends under matched optimization and per-model calibration.

**Why AURA serves the Classical backend by default:**
- **Confirmatory evaluation ($N = 56,534$ held-out CheXpert patients, pre-registered):** under matched default training, classical PoE outperforms the VQC (NLL `1.1157` vs `1.1362`, $\Delta	ext{NLL} = +0.0205$ nats). After a matched 36-configuration search, the selected VQC checkpoint is population-equivalent (`1.1144` vs `1.1170`); post hoc, its 10-seed mean difference is $+0.0001$ nats, equivalence fails under class-balanced averaging ($\Delta	ext{NLL}_{	ext{macro}} = +0.0301$ nats; Malignancy $+0.1446$ nats), and the search needs **92.7× more training compute** (`14,969 s` vs `161 s`).
- **Simple classical surrogates achieve lower loss:** order-1 trigonometric (`1.1097`, s = 0.5) and polynomial (`1.1092`) logistic regressions beat both the tuned VQC (`1.1144`) and PoE (`1.1170`).
- **Institutional transfer (MIMIC-CXR → CheXpert):** across 10 retrained seeds all heads degrade comparably (+0.120 to +0.143 nats).

Small built-in benchmark on real MIMIC-CXR evidence, each backend temperature-scaled on its own calibration split (`py -m aura.aura_cli bench` → `aura/artifacts/benchmark.json`):

| backend (real held-out, n=69) | accuracy | ECE | macro AUROC |
|---|---|---|---|
| quantum VQC | 0.6377 | 0.2381 | 0.7696 |
| classical PoE | **0.6957** | 0.2194 | **0.7875** |
| learnable head | 0.6232 | **0.1879** | 0.7306 |

At n=69 these differences are not statistically resolvable (McNemar p ≥ 0.125 under every pairing).

Full benchmark scripts, pre-registration protocol, and accompanying manuscript are maintained separately in `bench/`, `docs/`, and `manuscript/`.

---

## Repository Layout

```
aura/
├── aura/                       # Core clinical copilot package
│   ├── apps/web/               # Zero-dependency clinical web console
│   ├── artifacts/              # Shipped weights, temperature scalings, registries
│   ├── backend/                # Modality router, DICOM/NIfTI intake, BraTS brain engine
│   ├── common/                 # Shared utilities, config, logging
│   ├── gateway/                # FastAPI HTTP/WebSocket routes, auth, preflight
│   ├── ml/                     # Training, calibration, conformal, quantum & evaluation code
│   ├── schemas/                # Shared Pydantic contracts
│   ├── services/               # Modular engines (vision, fusion, reasoning, safety, explain, recommend, report, memory)
│   ├── tests/                  # 70+ automated pytest suites
│   └── aura_cli.py             # Main CLI entrypoint
├── bench/                      # Symmetric benchmarking & multi-seed evaluation harnesses
├── deploy/                     # Deployment configs & hospital-IT helpers
├── docs/                       # Architecture guides, install docs, audits, figures
├── manuscript/                 # Accompanying evaluation manuscript & supplementary materials
├── media/                      # UI screenshots & visual assets
├── results/                    # Verified benchmark artifacts & manifests
├── scripts/                    # Asset generation & utility scripts
├── Dockerfile                  # Production container image
├── docker-compose.yml          # Single-host & PostgreSQL deployment stack
├── pyproject.toml              # Package metadata & backend defaults
├── reproduce_paper.py          # 1-command artifact & drift verification
├── audit_all.py                # Statistical significance & calibration audit
├── WHAT_IS_AURA.md             # Deep-dive product & pipeline walkthrough
├── CONTRIBUTING.md             # Contribution guidelines
├── SECURITY.md                 # Security, HIPAA & responsible disclosure policy
└── LICENSE                     # Apache 2.0
```

---

## Contributing, Security & License

- **Walkthrough:** Read [WHAT_IS_AURA.md](WHAT_IS_AURA.md) for a detailed stage-by-stage explanation of the pipeline.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow, code style, and test requirements.
- **Security & Privacy:** See [SECURITY.md](SECURITY.md) for vulnerability reporting and clinical deployment safeguards.
- **License:** Released under the [Apache 2.0 License](LICENSE).
- **Maintainer:** Sivaguru R. M. ([@Sivaguru-2008](https://github.com/Sivaguru-2008) · [sivagurumurugan1@gmail.com](mailto:sivagurumurugan1@gmail.com))
