# 🛡️ Project KALADRISHTI: Multi-Dimensional Cyber Threat Horizon Forecasting Shield

[![Live App](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B.svg)](https://kaladrishti-6xguwawll2pkhigsrfkudx.streamlit.app/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Project KALADRISHTI v2.0** ("Live Machine-Speed Shield") is an end-to-end, zero-leakage cyber threat intelligence and downstream horizon forecasting engine. Designed to counter sub-10-hour AI-accelerated threat planning and emerging rebranded threat groups, KALADRISHTI integrates **live CISA KEV and NIST NVD 2.0 telemetry**, **Strategy B dynamic CVE token embeddings**, **Homoscedastic Multi-Task Deep Learning**, **Unsupervised Gaussian Mixture Model (GMM) behavioral routing**, and **Teacher-Forced Dual-Engine Horizon Forecasting** to predict threat actor attribution, active exploit weaponization, and downstream sector/asset vulnerability across unseen future timelines.

---

## 🏛️ System Architecture (v2.0 Live Machine-Speed Shield)

```text
[Live Threat Telemetry]                     [Historical Incident Corpus]
(CISA KEV + NIST NVD 2.0)                   (VCDB, MITRE ATT&CK, NVD CVE)
            |                                             |
            v                                             v
[Live Metrics & CWE Extraction]            [Phase 2: Strategy B Tokenization]
(CVSS, Vector, KEV, Ransomware)              (<PAD>=0, <UNK_ZERO_DAY>=1)
            |                                             |
            |                                             v
            |                              [Phase 3: Stage 1 Multi-Task Net]
            |                                - cve_emb (32) + Context (8) = X1 (40)
            |                                - Dual Heads: Actor (27) + MITRE (21)
            |                                             |
            +--------------------+------------------------+
                                 |
                                 v
                 [Phase 4: Hybrid GMM Routing Gate]
                   - Primary Gate: VCDB Nation-State Registry (>= 50% conf)
                   - Dynamic Behavioral Fingerprinting:
                     Live CVSS & KEV boosts Velocity & TTP Difficulty
                   - Secondary Floor: GMM APT Posterior >= 65%
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
          [ROUTE A ENGINE]                [ROUTE B ENGINE]
       (Strategic APT Targets)        (Opportunistic Attack Surface)
       X2 in R^88 -> 21 Assets        X2 in R^88 -> 21 Verticals
                 |                               |
                 +---------------+---------------+
                                 |
                                 v
              [Machine-Speed Containment Horizon Clock]
               - CRITICAL: <10 Hours (Active KEV or Network CVSS >= 9.0)
               - HIGH: 24–72 Hours (CVSS >= 7.5 Rapid Weaponization)
               - STANDARD: 7–15 Days (Opportunistic Surface)
```

---

## 🔬 Core Innovations & v2.0 Engineering Breakthroughs

### 1. Live CISA KEV & NIST NVD 2.0 Telemetry Coupling
- Queries live CISA Known Exploited Vulnerabilities (1,800+ actively exploited CVEs) and NIST NVD REST API 2.0.
- Extracts real-time CVSS base metrics, network exploit vectors, weakness enumerations (CWE), and documented ransomware extortion campaigns.
- Utilizes an 8-hour memory cache (`ttl=28800`) with a transparent user-agent to ensure zero API rate-limit penalties while maintaining up-to-date threat feeds.

### 2. Behavioral Fingerprinting Override for Novel Zero-Days
- In standard machine learning pipelines, unindexed zero-days with unknown threat actors default to low-priority opportunistic clustering.
- KALADRISHTI v2 dynamically boosts Phase 4 `operational_velocity` and `ttp_difficulty` indicators using live CVSS severity and CISA KEV exploitation status.
- **Impact:** Actively exploited zero-days (e.g. `CVE-2024-3400` or novel `<UNK_ZERO_DAY>` exploits) automatically clear the GMM 65% confidence floor and route to **Route A** strategic defense engines without modifying model weights.

### 3. Sub-10-Hour Machine-Speed Containment Clock
- Addresses the compression of exploit-to-weaponization timelines driven by AI-assisted offensive planning:
  - **`CRITICAL: <10 Hours`**: Triggered by active CISA KEV status or critical Network RCE (`CVSS >= 9.0`). Mandates immediate system isolation.
  - **`HIGH: 24–72 Hours`**: Triggered by `CVSS >= 7.5`. Indicates imminent campaign operationalization.
  - **`STANDARD: 7–15 Days`**: Baseline exposure window for routine vulnerability management.

### 4. Zero-Leakage Chronological Quarantining
- **Training Corpus (2021–2025):** 999 incidents used for model training, Kendall & Gal homoscedastic uncertainty parameter tuning, and teacher forcing.
- **Quarantined Test Set (2026):** 7 incidents strictly quarantined from all training and threshold calculations, providing unbiased out-of-sample temporal validation.

### 5. Strategy B Alphanumeric Embedding & Deterministic CWE Mapping
- Replaces sparse binary indicators with a continuous 32-dimensional embedding space with `<PAD>` ($0$) and `<UNK_ZERO_DAY>` ($1$) tokens.
- Cross-references incoming software weaknesses against deterministic MITRE ATT&CK tradecraft mappings (e.g., `CWE-89` SQLi $\to$ `T1190`, `CWE-77/78` Command Injection $\to$ `T1059`).

---

## 📁 Repository Structure

```text
KalaDrishti/
├── .streamlit/
│   └── config.toml             # Custom dark cyber-defense shield UI theme
├── artifacts/                  # Serialized PyTorch checkpoints & vocabularies
│   ├── kaladrishti_phase2_artifacts.pt
│   ├── stage1_kaladrishti_best.pt
│   ├── phase4_routed_outputs.pt
│   └── kaladrishti_stage2_final.pt
├── src/
│   ├── __init__.py             # Public API exports
│   ├── models.py               # PyTorch Stage1MultiTaskNet & Stage2ForecastEngine
│   ├── live_feeds.py           # Live CISA KEV & NIST NVD 2.0 API connector
│   └── inference.py            # High-performance CPU pipeline & GMM routing logic
├── app.py                      # Multi-tab Streamlit dashboard application
├── requirements.txt            # Minimal, CPU-pinned wheel dependencies
├── test_smoke.py               # Baseline validation suite (100% backward compatible)
├── test_live_shield.py         # v2.0 Live threat shield & containment clock test suite
├── LICENSE                     # MIT License (2026 Ashish Mittal)
└── README.md                   # System documentation & deployment specifications
```

---

## 🚀 Quickstart & Local Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/your-org/KalaDrishti.git
cd KalaDrishti

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run Verification Test Suites
```bash
# Run baseline multi-task and benchmark checks
python test_smoke.py

# Run v2 live CISA KEV + NVD API and containment clock verification
python test_live_shield.py
```

### 3. Launch the Web Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🌐 Deploying to Hugging Face Spaces (CPU Tier)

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

## 📜 Incident Corpus & Benchmarks

- **Corpus:** 1,006 validated incidents extracted from the VERIS/VCDB corpus (2021–2026), mapped against 718 MITRE ATT&CK v24.11 techniques and 142,105 NVD CVE records.
- **2026 Out-of-Sample Results:** Evaluated autonomously on the quarantined 2026 test set without data leakage.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
