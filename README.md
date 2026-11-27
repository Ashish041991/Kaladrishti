---
title: Project KALADRISHTI
emoji: ðŸ›¡ï¸
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
license: mit
---

[![Open in Streamlit](https://streamlit.io)](https://kaladrishti-6xguwawll2pkhigsrfkudx.streamlit.app/)

# ðŸ›¡ï¸ Project KALADRISHTI: Multi-Dimensional Cyber Threat Horizon Forecasting Shield

[![Hugging Face Spaces](https://img.shields.io/badge/ðŸ¤—%20Hugging%20Face-Spaces%20CPU-yellow.svg)](https://huggingface.co/spaces)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Project KALADRISHTI** is an end-to-end, zero-leakage cyber threat intelligence and downstream horizon forecasting engine. Unlike static vulnerability scanners that discard rare zero-day exploits or rely on brittle rules, KALADRISHTI combines **Strategy B dynamic CVE token embeddings**, **Homoscedastic Multi-Task Deep Learning**, **Unsupervised Gaussian Mixture Model (GMM) behavioral routing**, and **Teacher-Forced Dual-Engine Horizon Forecasting** to predict both threat actor attribution and downstream sector/asset vulnerability across unseen future timelines.

---

## ðŸ›ï¸ System Architecture

```text
                               +-----------------------------+
                               |     Incoming Incident       |
                               | (CVEs, Sector, Asset, Action)|
                               +--------------+--------------+
                                              |
                                              v
                               +-----------------------------+
                               |  Phase 2: Strategy B        |
                               |  Regex CVE Tokenizer        |
                               |  (<PAD>=0, <UNK_ZERO_DAY>=1)|
                               +--------------+--------------+
                                              |
                                              v
                               +-----------------------------+
                               | Phase 3: Stage 1 Multi-Task |
                               | cve_emb (32) + Context (8)  |
                               |     Latent X1 in R^40       |
                               +-------+--------------+------+
                                       |              |
                      +----------------+              +----------------+
                      v                                                v
          +-----------------------+                        +-----------------------+
          | Threat Actor Logits   |                        | MITRE ATT&CK Logits   |
          | (27 Actor Classes)    |                        | (21 Active Techniques)|
          +-----------+-----------+                        +-----------+-----------+
                      |                                                |
                      +----------------+              +----------------+
                                       |              |
                                       v              v
                               +-----------------------------+
                               |  Phase 4: Hybrid GMM Gate   |
                               |  - Primary: VCDB Registry   |
                               |  - Secondary: 3D Behav. GMM |
                               |    (>= 65% Confidence Floor)|
                               +--------------+--------------+
                                              |
                        +---------------------+---------------------+
                        |                                           |
                        v                                           v
           [ROUTE A: STRATEGIC APT]                    [ROUTE B: OPPORTUNISTIC]
           High-Consequence Targeted Attack             Broad Surface Exposure
           X2 in R^88 -> Linear Engine                  X2 in R^88 -> Linear Engine
                        |                                           |
                        v                                           v
           Forecasted Strategic Asset                   Forecasted Adjacent Exposed
           Compromise Targets (21 Classes)              NAICS Verticals (21 Classes)
```

---

## ðŸ”¬ Core Innovations & Engineering Highlights

### 1. Zero-Leakage Chronological Quarantining
- **Training Partition (2021â€“2025):** 999 incidents used for model optimization, hyperparameter tuning, and teacher forcing.
- **Test Partition (2026):** 7 incidents strictly quarantined from all training, loss computation, and threshold fitting. Used exclusively for autonomous out-of-sample validation.

### 2. Strategy B Alphanumeric Tokenization with Zero-Day Fallback
Standard Multi-Label Binarizers prune rare and single-occurrence vulnerabilities, inadvertently stripping out the most critical zero-day exploits. KALADRISHTI employs **Strategy B regex extraction** (`CVE-\d{4}-\d{4,7}`) mapped into a 32-dimensional embedding space:
- `<PAD>` $\to 0$
- `<UNK_ZERO_DAY>` $\to 1$ (accommodates novel 2026+ zero-days with zero pipeline failure)
- Dual **Mean/Max Pooling** compresses variable-length vulnerability lists into a uniform continuous vector.

### 3. Homoscedastic Multi-Task Loss Weighting
Stage 1 jointly optimizes 27-class Threat Actor classification alongside 21-label multi-hot MITRE ATT&CK technique prediction using Kendall & Gal learnable task noise parameters ($\sigma_{\text{actor}}, \sigma_{\text{mitre}}$):
$$\mathcal{L}_{\text{total}} = \frac{1}{2}\exp(-\log \sigma_{\text{actor}}^2) \mathcal{L}_{\text{actor}} + \frac{1}{2}\log \sigma_{\text{actor}}^2 + \frac{1}{2}\exp(-\log \sigma_{\text{mitre}}^2) \mathcal{L}_{\text{mitre}} + \frac{1}{2}\log \sigma_{\text{mitre}}^2$$

### 4. Hybrid Routing Gate with 65% GMM Floor
Directs incidents to the optimal downstream forecasting engine based on sophisticated threat indicators:
1. **Primary Gate:** Matches known nation-state threat actors from VCDB registry with $\ge 50\%$ confidence $\to$ **Route A**.
2. **Secondary Gate (Unsupervised GMM):** Extracts 3 dynamic behavioral indicators:
   - *Operational Velocity:* Concurrency of CVEs and multi-action exploit varieties.
   - *TTP Difficulty Tier:* Weighted dot-product favoring persistence, privilege escalation, and exfiltration techniques.
   - *Commercial Valuation:* NAICS vertical sensitivity combined with server/database asset criticality.
   - Incidents scoring $\ge 65\%$ posterior probability for the APT cluster are elevated to **Route A**; otherwise assigned to **Route B**.

### 5. Teacher-Forced Dual-Engine Horizon Forecasting
Constructs an enriched feature representation $X_2 \in \mathbb{R}^{88} = [X_1 (40) \parallel \text{Actor Probs} (27) \parallel \text{TTP Probs} (21)]$:
- **Route A Engine:** Predicts the most likely downstream *Strategic Destination Asset* ($Y_{2A} \in \mathbb{R}^{21}$).
- **Route B Engine:** Predicts adjacent *Exposed Infrastructure Verticals* ($Y_{2B} \in \mathbb{R}^{21}$).
- During training, Phase 6 Teacher Forcing injects true labels whenever Stage 1 misclassifies an actor or TTP, stabilizing training dynamics while allowing 100% autonomous evaluation at inference time.

---

## ðŸ“ Repository Structure

```text
KalaDrishti/
â”œâ”€â”€ .streamlit/
â”‚   â””â”€â”€ config.toml             # Custom dark cyber-defense shield UI theme
â”œâ”€â”€ artifacts/                  # Serialized PyTorch checkpoints & vocabularies
â”‚   â”œâ”€â”€ kaladrishti_phase2_artifacts.pt
â”‚   â”œâ”€â”€ stage1_kaladrishti_best.pt
â”‚   â”œâ”€â”€ phase4_routed_outputs.pt
â”‚   â””â”€â”€ kaladrishti_stage2_final.pt
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ __init__.py             # Public API exports
â”‚   â”œâ”€â”€ models.py               # PyTorch Stage1MultiTaskNet & Stage2ForecastEngine
â”‚   â””â”€â”€ inference.py            # High-performance CPU pipeline & GMM routing logic
â”œâ”€â”€ app.py                      # Multi-tab Streamlit dashboard application
â”œâ”€â”€ requirements.txt            # Minimal, CPU-pinned wheel dependencies
â”œâ”€â”€ test_smoke.py               # Automated pipeline validation test suite
â””â”€â”€ README.md                   # System documentation & deployment specifications
```

---

## ðŸš€ Quickstart & Local Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/your-org/KalaDrishti.git
cd KalaDrishti

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
```bash
python test_smoke.py
```

### 3. Launch the Web Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## ðŸŒ Deploying to Hugging Face Spaces (CPU Tier)

1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/new-space):
   - **Space SDK:** Streamlit
   - **Hardware:** CPU Basic (Free 2 vCPU / 16GB RAM)
2. Push this repository directly:
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR_USERNAME/Project-KALADRISHTI
   git push space main
   ```
3. The Space will automatically install the CPU-optimized wheels from `requirements.txt` and launch `app.py`.

---

## ðŸ“œ Incident Corpus & Benchmarks

- **Corpus:** 1,006 validated incidents extracted from the VERIS/VCDB corpus (2021â€“2026), mapped against 718 MITRE ATT&CK v24.11 techniques and 142,105 NVD CVE records.
- **2026 Out-of-Sample Results:** Evaluated autonomously on the quarantined 2026 test set without data leakage.

---

## ðŸ“„ License
This project is licensed under the [MIT License](LICENSE).

