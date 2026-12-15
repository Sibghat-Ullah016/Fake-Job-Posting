# Fake Job Posting Detection (2-Layer Hybrid PyTorch + Policy Guardrail)

A leakage-free deep learning pipeline and interactive Streamlit demo for detecting fraudulent job postings on the [Kaggle Real/Fake Job Posting Prediction dataset](https://www.kaggle.com/shivamb/real-or-fake-fake-jobposting-prediction) (17,880 postings: 17,014 legitimate, 866 fraudulent — 4.84% fraud rate).

## Team Members
- **Sibghat Ullah**
- **Khalil**
- **Husnain**

## Transparent 2-Layer Hybrid Architecture
1. **Layer 1 — Leakage-Free PyTorch MLP ([job_posting.py](job_posting.py), [network.py](network.py), [main.py](main.py)):**
   - All transformers (`TfidfVectorizer`, `OneHotEncoder`, `StandardScaler`) live inside a `sklearn.pipeline.Pipeline` + `ColumnTransformer` so they are fit **strictly inside each CV training fold**.
   - **Combined Text TF-IDF:** Merges `title`, `company_profile`, `description`, `requirements`, and `benefits` (`stop_words="english"`, `sublinear_tf=True`, `ngram_range=(1, 2)`, `max_features=3000`). Normalizes **both** Kaggle anonymized hashes (`#URL_#`, `#EMAIL_#`, `#PHONE_#`) **and** live contact patterns (real emails, URLs, phone numbers) into `tok_url`, `tok_email`, `tok_phone` + binary presence flags.
   - **Domain Signal Flags & Categoricals:** Missingness flags (`company_profile`, `requirements`, `benefits`, `department`), `log1p`-transformed + `StandardScaler`-scaled `salary_range` with `has_salary`, 3 clean binary flags, and `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` on 5 categoricals + extracted `country`.
   - **Regularized Binary MLP:** 3-layer MLP (`input_size -> 128 -> 64 -> 1`) with `BatchNorm1d`, `ReLU`, `Dropout(0.3)`, `BCEWithLogitsLoss`, moderated fold `pos_weight = sqrt(n_neg / n_pos)` (~4.43), `ValidSplit(0.15, stratified=True)`, and `EarlyStopping(patience=8, load_best=True)`.
2. **Layer 2 — Modern Scam Policy Guardrail ([app.py](app.py)):**
   - Because the EMSCAD/Kaggle dataset dates from 2012–2014, modern scam vocabulary (`telegram`, `whatsapp`, `usdt`, `crypto`, `zelle`, `refundable deposit`) is out-of-vocabulary for TF-IDF.
   - `app.py` runs an independent, transparent rule layer alongside the unmodified Layer 1 ML Fraud Risk Score, flagging (a) upfront payment/deposit/bank-detail requests, (b) crypto/irreversible payment rails, and (c) off-platform encrypted chat onboarding.

## Experimental Progression & Honest Evaluation (17,880 Rows, 5-Fold CV)
| Stage / Evaluation Protocol | OOF ROC-AUC | OOF PR-AUC | Fraud Precision | Fraud Recall | Fraud F1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Original Baseline (leaky TF-IDF, 8-layer MLP) | — | — | 0.7627 | 0.5566 | 0.6435 |
| Phase 2A PyTorch MLP (leak-free, 341 old features) | — | 0.8211 | — | — | 0.7612 |
| LogisticRegression Benchmark (upgraded features, tuned) | 0.9872 | 0.8523 | 0.7557 | 0.8072 | 0.7806 |
| **Final PyTorch MLP — Row-Level CV (Default `0.5000`)** | **0.9853** | **0.9011** | 0.7320 | **0.8672** | 0.7939 |
| **Final PyTorch MLP — Row-Level CV (OOF-Tuned `0.7565`)** | **0.9853** | **0.9011** | **0.8684** | 0.8152 | **0.8410** |
| **Final PyTorch MLP — Strict Nested Leave-One-Fold-Out CV** | **0.9853** | **0.9011** | 0.8649 | 0.8129 | **0.8381** |
| **Final PyTorch MLP — Unseen-Company `StratifiedGroupKFold`** | **0.9335** | **0.6927** | 0.7107 | 0.5589 | **0.6257** |

## Known Limitations & Future Work
- **Company Profile Overlap:** 78.5% of rows (14,036 / 17,880) share a repeated non-empty `company_profile`. Under strict unseen-company `StratifiedGroupKFold`, PR-AUC is `0.6927` and Fraud F1 is `0.6257` vs. `0.9011` / `0.8410` under row-level `StratifiedKFold`.
- **Dataset Era & Calibration:** `pos_weight ≈ 4.43` shifts raw probabilities upward (which is why the tuned boundary is `0.7565`, confirmed via strict nested CV F1 `0.8381`, delta `-0.0029`). Future work can add Platt/isotonic calibration and modern scam datasets with Transformer embeddings (e.g., DistilBERT).

## Setup & Usage (Windows PowerShell, CPU-Only)
1. **Create and activate virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies (lightweight CPU-only PyTorch):**
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
3. **Download the Kaggle dataset** (`fake_job_postings.csv`) and place it at `data\raw\fake_job_postings.csv` (raw CSVs are excluded from Git via `.gitignore`).
4. **Run Stratified 5-Fold CV evaluation (optional `--benchmark` for LogisticRegression comparison):**
   ```powershell
   python main.py --data data\raw\fake_job_postings.csv
   ```
5. **Train on full dataset and save model artifact (`artifacts/model.joblib`):**
   ```powershell
   python train_and_save.py --data data\raw\fake_job_postings.csv --out artifacts/model.joblib
   ```
6. **Launch the live Streamlit demo:**
   ```powershell
   streamlit run app.py
   ```
