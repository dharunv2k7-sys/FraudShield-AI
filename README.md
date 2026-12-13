# 🛡️ FraudShield AI — Intelligent Financial Fraud Detection

**Machine Learning + Deep Learning + Graph ML**

FraudShield AI is an end-to-end intelligent financial fraud detection platform that analyzes transaction datasets, profiles per-account behavioral drift, detects previously unseen (zero-day) fraud via unsupervised deep learning anomaly detection, uncovers coordinated mule and shared-infrastructure rings via Graph Neural Networks (GraphSAGE), outputs calibrated fraud probability scores (`0%–100%`), and visualizes suspicious transaction networks interactively.

---

## ✨ Key Capabilities

1. **Financial Transaction Dataset Analysis & Simulation**
   - Realistic multi-pattern transaction generator (`18,000` transactions, `600` accounts, `120` merchants) with known fraud typologies (`card_testing_burst`, `account_takeover`, `mule_ring`, `structuring_smurfing`, `impossible_travel`) and **held-out zero-day unseen fraud typologies** (`unseen_crypto_drain`, `unseen_coordinated_micro_burst`).
   - Built-in CSV schema normalizer (`load_and_normalize_csv`) for analyzing custom uploaded transaction datasets.
2. **Suspicious Pattern & Behavioral Drift Detection**
   - Causal per-account rolling velocity (`1h`, `24h`), spending z-score against user baselines, time-of-day cyclical encoding, impossible travel flags, structuring/smurfing (`$9,000–$9,999`) detection, and device/country novelty tracking.
   - Human-readable pattern tags (`HIGH_VELOCITY_BURST`, `IMPOSSIBLE_TRAVEL`, `STRUCTURING_NEAR_10K`, `NEW_DEVICE_SPEND_SPIKE`, `ODD_HOUR_HIGH_RISK_GEO`, `SHARED_INFRASTRUCTURE_RING`).
3. **Hybrid Three-Pillar Detection Engine**
   - **Tabular ML + Deep MLP (`TabularFraudClassifier`)**: Native LightGBM GBDT Booster + PyTorch Tabular MLP trained with imbalance weighting and feature attribution.
   - **Deep Learning Anomaly Detection (`UnseenFraudAnomalyDetector`)**: Symmetric PyTorch Deep Autoencoder + Pure-NumPy Isolation Forest trained **strictly on legitimate transactions** to detect previously unseen fraud patterns via reconstruction error and isolation depth.
   - **Graph ML (`GraphMLFraudModel`)**: NetworkX multi-entity graph construction (`Account`, `Merchant`, `Device`, `IP`) + 2-layer PyTorch **GraphSAGE** neural network aggregating account topology, PageRank, clustering, and shared-device/IP ring signals.
   - **Hybrid Risk Fusion (`FraudShieldEnsemble`)**: Combines all three pillars with zero-day anomaly and graph-ring safeguards to yield calibrated `fraud_probability`, `risk_tier` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and recommended actions.
4. **Interactive Network Visualization & Live Dashboard**
   - **Streamlit Dashboard** with Plotly analytics, Zero-Day benchmark panel, interactive **PyVis** & **Plotly** suspicious network graph explorer, live transaction probability scorer, and batch CSV scoring/export.
   - **FastAPI REST Backend** (`/health`, `/predict`, `/analyze-batch`, `/graph/subgraph`, `/metrics`).

---

## 🏗️ Architecture

```
Transactions (CSV / Simulator / Live API)
   │
   ├──► Behavioral & Velocity Profiler ────────────────────┐
   │      (z-score, 1h/24h velocity, impossible travel)    │
   │                                                       ▼
   ├──► Multi-Entity Transaction Graph ──► GraphSAGE ──► Graph Risk (P_graph)
   │      (Accounts, Devices, IPs, Rings)                  │
   │                                                       ▼
   ├──► Tabular LightGBM + PyTorch MLP ───────────────► ML Prob (P_ml) ──► Hybrid Risk Fusion ──► Fraud Probability [0..1]
   │                                                       ▲                  & Risk Tier + Pattern Explanations
   └──► Deep Autoencoder + Isolation Forest ──────────► Anomaly Score (P_anom)
          (Trained ONLY on normal transactions)
```

---

## 📊 Observed Evaluation Results (Chronological + Zero-Day Holdout Split)

Evaluated on `4,500` held-out test transactions (`4,202` legitimate, `298` fraudulent including `179` zero-day unseen fraud cases never shown during supervised training):

| Model Pillar | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tabular ML (LightGBM + MLP)** | 1.0000 | 0.9998 | 1.0000 | 0.6946 | 0.8198 |
| **Deep Anomaly (Autoencoder + IsoForest)** | 0.9531 | 0.8096 | 0.5947 | 0.7584 | 0.6667 |
| **Graph ML (GraphSAGE + Network)** | 0.9137 | 0.7064 | 0.1529 | 0.9866 | 0.2647 |
| **FraudShield Hybrid Ensemble** | **0.9985** | **0.9756** | **0.9138** | **0.9966** | **0.9535** |

### Zero-Day Unseen Fraud Benchmark (`179` held-out unseen fraud transactions)
- **Tabular ML Alone Recall (`>= 0.50`)**: `49.72%`
- **Deep Anomaly Detector Recall (`>= 0.55`)**: `60.34%`
- **Graph ML Recall (`>= 0.50`)**: `97.77%`
- **FraudShield Hybrid Ensemble Recall**: **`100.00%`** (at both Medium `>= 0.35` and High `>= 0.65` thresholds, achieving `99.66%` overall recall across `298` fraud cases).

---

## 🚀 Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Training, Evaluation & Artifact Generation
```bash
python scripts/run_pipeline.py
```

### 3. Launch the Interactive Dashboard (Streamlit)
```bash
streamlit run fraudshield/dashboard/app.py
```

### 4. Launch the Real-Time REST API (FastAPI)
```bash
uvicorn fraudshield.api.server:app --reload --port 8000
```
Interactive API docs will be available at `http://127.0.0.1:8000/docs`.

### 5. Run Automated Tests
```bash
pytest -v
```

---

## 📁 Project Structure

```
fraudshield/
├── config.py                  # Pipeline & model hyperparameters, thresholds
├── pipeline.py                # End-to-end training, evaluation, persistence & inference
├── data/
│   ├── generator.py           # Realistic transaction & fraud-ring simulator
│   └── loader.py              # CSV ingestion, schema normalization & EDA summary
├── features/
│   ├── behavioral.py          # Causal per-account baselines, velocity & pattern detection
│   └── graph_features.py      # NetworkX entity graph, centrality & suspicious ring extraction
├── models/
│   ├── ml_classifier.py       # Native LightGBM GBDT + PyTorch Tabular MLP
│   ├── anomaly_detector.py    # PyTorch Deep Autoencoder + Isolation Forest (normal-only fit)
│   ├── graph_ml.py            # PyTorch 2-layer GraphSAGE network + infra ring fusion
│   └── ensemble.py            # Hybrid FraudShield risk fusion & explanation engine
├── utils/
│   └── math_utils.py          # Pure-NumPy scalers, Isolation Forest & evaluation metrics
├── api/
│   └── server.py              # FastAPI REST endpoints
└── dashboard/
    └── app.py                 # Streamlit multi-tab fraud intelligence UI + PyVis/Plotly graphs
scripts/
└── run_pipeline.py            # CLI pipeline runner
tests/
└── test_fraudshield.py        # Unit & integration tests (including FastAPI TestClient)
```

---

## 📄 License
MIT License — see [LICENSE](LICENSE).
