# Fake Job Posting Detection — 2-Layer Hybrid ML System

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.15%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

A leakage-free PyTorch deep learning pipeline and transparent **2-Layer Hybrid Fraud Detection System** trained on 17,880 real-world job postings (4.84% fraud rate), combining a regularized binary MLP with an independent modern scam policy guardrail and ~121 ms CPU-only inference.

> **[Live Interactive Demo — Streamlit Cloud](https://fake-job-posting-ytbnh59sshdbksflbjwdba.streamlit.app/)** *(includes 3 one-click live test presets: Legitimate Backend Role, Classic Urgent Scam, and AI Telegram/USDT Policy Override)*

---

## Why This Project Stands Out
- **+19.75 pts Fraud F1 Gain via Leakage-Free Engineering:** Eliminated pre-split TF-IDF leakage, unscaled 15M salary magnitudes, and 60–66% stop-word waste from our initial Prototype v1 (`64.35%` F1), reaching **0.9011 PR-AUC** and **84.10% Fraud F1** (+224 more scams caught, -43 fewer false alarms) and beating a classical `LogisticRegression` baseline by **+12.13% Precision** at identical `81.52%` Recall.
- **Honest 6-Issue Generalization & Calibration Audit:** Quantified real-world failure modes before deployment—including **78.5%** employer profile repetition (`StratifiedGroupKFold` unseen-company `PR-AUC 0.6927` / `F1 62.57%`), strict leave-one-fold-out threshold stability (`83.81%` F1, `-0.0029` delta), calibration (`Brier 0.0164`, `ECE 0.0218`), and controlled startup fairness (`0 / 50` genuine jobs flipped Fake when blanking profile & logo).
- **Transparent 2-Layer Hybrid Architecture (`~121 ms` CPU):** Our audit proved **13 / 15** modern scam keywords (`telegram`, `whatsapp`, `usdt`, `crypto`, `zelle`, `deposit`) are 100% out-of-vocabulary in the 2012–2014 EMSCAD dataset. Rather than tampering with ML scores, our Streamlit app pairs unmodified Layer 1 PyTorch risk scores (`5.27 MB`, auto-fetched from GitHub Releases with SHA-256 verification) alongside an independent Layer 2 Modern Scam Policy Guardrail.

---

## System Architecture

![2-Layer Hybrid Architecture](assets/hybrid_architecture.png)



- **Layer 1 (Statistical ML — `job_posting.py`, `network.py`, `main.py`):** Unified 5-column bigram `TfidfVectorizer(max_features=3000, stop_words="english", sublinear_tf=True)`, dual Kaggle-hash & live email/URL/phone normalization (`tok_email`/`tok_url`/`tok_phone`, 3.3x fraud signal), 4 missingness flags (`company_profile` 9.27x signal), `log1p`-scaled salary + `StandardScaler`, and `OneHotEncoder(min_frequency=10)` feeding a 3-layer regularized PyTorch MLP (`BatchNorm1d`, `ReLU`, `Dropout(0.3)`, `BCEWithLogitsLoss`, moderated `pos_weight = sqrt(n_neg/n_pos) ≈ 4.43`, `Adam(lr=0.001)`, `EarlyStopping`).
- **Layer 2 (Security Policy — `app.py`):** Never alters Layer 1 probabilities; transparently catches contemporary OOV fraud tactics (refundable deposits, USDT/Zelle/wire transfers, Telegram/WhatsApp recruiting).

---

## Verified Benchmarks & Honest Audit Summary
Evaluated on the public [EMSCAD / Kaggle dataset](https://www.kaggle.com/shivamb/real-or-fake-fake-jobposting-prediction) (Vidros et al., 2017 — **17,880 rows**: `17,014` Real [95.16%], `866` Fake [4.84%]) using reproducible 5-fold cross-validation (`SEED = 42`, zero preprocessing leakage):

| Stage / Evaluation Protocol | OOF ROC-AUC | OOF PR-AUC | Fraud Precision | Fraud Recall | Fraud F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Prototype v1 (Initial 8-Layer MLP, leaky TF-IDF) | — | — | 76.27% | 55.66% | 64.35% |
| Phase 2A PyTorch MLP (leak-free, 341 old features) | 0.9723 | 0.8211 | 82.48% | 70.67% | 76.12% |
| Classical Benchmark (`LogisticRegression`, tuned `0.7408`) | 0.9872 | 0.8527 | 74.71% | 81.52% | 77.97% |
| **Final Phase 2.5 PyTorch MLP — Row CV (Default `0.5000`)** | **0.9853** | **0.9011** | 73.20% | **86.72%** | 79.39% |
| **Final Phase 2.5 PyTorch MLP — Row CV (Tuned `0.7565`)** | **0.9853** | **0.9011** | **86.84%** | **81.52%** | **84.10%** |
| **Strict Leave-One-Fold-Out Nested CV (Zero Threshold Bias)** | **0.9853** | **0.9011** | 86.49% | 81.29% | **83.81%** |
| **Unseen-Company `StratifiedGroupKFold` (Zero Company Overlap)** | **0.9335** | **0.6927** | 71.07% | 55.89% | **62.57%** |

**Key Audit Takeaways:**
- **Confusion Matrix (`@ 0.7565`):** `16,907 TN` | `107 FP` (`0.63%` false-alarm rate) | `160 FN` | `706 TP` (`81.52%` scams caught).
- **Calibration & Startup Fairness:** `Brier = 0.0164`, `ECE (10 bins) = 0.0218` (`pos_weight ≈ 4.43` shifts raw scores upward, motivating the `75.65%` threshold and honest *"ML Fraud Risk Score"* label). Blanking `company_profile` and `has_company_logo` on 50 genuine jobs shifted mean score `0.0042 -> 0.1351` with **`0 / 50` (0.0%) false-positive flips** at `0.7565`.

---

## Quickstart (Local & Cloud)

### 1. Run the Interactive App Instantly (Auto-Downloads Verified Model)
No dataset download or training is required to run the demo. On first launch, `app.py` automatically fetches `artifacts/model.joblib` (`5.27 MB`) from [GitHub Releases `v1.0.0`](https://github.com/Sibghat-Ullah016/Fake-Job-Posting/releases/tag/v1.0.0), verifies its **SHA-256 checksum** atomically, and caches it locally:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

*(Linux/macOS: `source .venv/bin/activate && pip install -r requirements.txt && streamlit run app.py`. `requirements.txt` pins CPU-only PyTorch wheels via `--extra-index-url https://download.pytorch.org/whl/cpu` and exact pickle-compatible versions for zero-drift cloud deployment.)*

### 2. Reproduce All 5-Fold CV Metrics & Retrain Locally
Download `fake_job_postings.csv` from [Kaggle](https://www.kaggle.com/shivamb/real-or-fake-fake-jobposting-prediction) to `data/raw/fake_job_postings.csv` (raw CSVs and model binaries stay excluded via `.gitignore`):

```powershell
# Reproduce Stratified 5-Fold CV metrics (+ optional --benchmark for LogisticRegression)
python main.py --data data\raw\fake_job_postings.csv --benchmark

# Retrain on all 17,880 rows and save artifacts/model.joblib (3,223 features, ~60–85s CPU)
python train_and_save.py --data data\raw\fake_job_postings.csv --out artifacts/model.joblib
```

---

## Planned v2 Roadmap
- **Image Poster OCR + Structured Field Extraction:** Add OCR ingestion for social-media/WhatsApp job flyer images so screenshot scams can be parsed directly into the 2-layer detector.
- **2024–2026 Fraud Corpus Retraining:** Curate labeled contemporary scams (Telegram/WhatsApp task scams, USDT/crypto deposits, LLM-authored listings) to train Layer 1 statistically on modern fraud vocabulary.
- **Pretrained Transformer Encoders (`DistilBERT` / `DeBERTa`):** Fine-tune compact Transformer models on GPU hardware to overcome TF-IDF's bag-of-words semantic ceiling.
- **Post-Hoc Probability Calibration & Group-Aware Training:** Apply Platt/Isotonic calibration (`CalibratedClassifierCV`) for true `0.50`-centered posterior probabilities and optimize regularization directly against `StratifiedGroupKFold`.

---

## Attribution & License

This system was independently audited, re-engineered, and deployed by **Sibghat Ullah**. The initial baseline prototype was adapted from the open-source [Erfaniaa/fake-job-posting-detection](https://github.com/Erfaniaa/fake-job-posting-detection) repository (`GPL-3.0`), then rebuilt from the ground up to eliminate pre-split TF-IDF data leakage, resolve salary-scaling defects, conduct a 6-issue generalization and calibration audit, add an independent Layer-2 Modern Scam Policy Guardrail, and ship as a cloud-deployed Streamlit application.

In compliance with the upstream open-source license, this repository is distributed under the **GNU General Public License v3.0 (`GPL-3.0`)** — see the [`LICENSE`](LICENSE) file for full details.

---

## Member
Re-built by **Sibghat Ullah** (BSIT, University of Sargodha).
