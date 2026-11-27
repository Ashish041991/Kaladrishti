"""Project KALADRISHTI: Multi-Dimensional Cyber Threat Horizon Forecasting Shield.

Production Web Dashboard for GitHub & Hugging Face Spaces (CPU tier).
"""

import os
import re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.inference import (
    load_kaladrishti_pipeline,
    get_validation_benchmarks,
    NAICS_DESCRIPTIONS,
    HIGH_TIER_TTPS,
    KaladrishtiPipeline
)


def get_width_kwargs() -> dict:
    """Return width parameter compatible with both Streamlit <1.40 and >=1.40."""
    try:
        v_parts = [int(p) for p in st.__version__.split(".")[:2]]
        if v_parts >= [1, 40]:
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


CONTAINER_WIDTH = get_width_kwargs()

# Page configuration
st.set_page_config(
    page_title="Project KALADRISHTI | Cyber Threat Horizon Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Cyber Threat Defense Operations
st.markdown("""
<style>
    .reportview-container {
        background: #0A0E17;
    }
    .metric-card {
        background: #131C2E;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .route-a-box {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid #EF4444;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 10px 0;
    }
    .route-b-box {
        background: rgba(14, 165, 233, 0.12);
        border: 1px solid #0EA5E9;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 10px 0;
    }
    .shield-header {
        font-family: 'Courier New', monospace;
        letter-spacing: 1px;
    }
    .badge-apt {
        background-color: #EF4444;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.8rem;
    }
    .badge-opp {
        background-color: #0EA5E9;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.8rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #131C2E;
        border-radius: 6px 6px 0px 0px;
        padding: 10px 20px;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #00FF66 !important;
        border-bottom: 2px solid #00FF66 !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_pipeline() -> KaladrishtiPipeline:
    """Load and cache the inference pipeline once per session."""
    return load_kaladrishti_pipeline(artifacts_dir="artifacts")


# Pre-configured scenario presets for quick testing
PRESETS = {
    "Scenario 1: MOVEit Transfer Campaign (Cl0p Ransomware, Multi-CVE)": {
        "cves": "CVE-2023-34362 CVE-2023-35036 CVE-2023-35708",
        "vertical": "52",
        "asset": "S - Web application",
        "actions": ["hacking", "malware"],
        "action_count": 4,
        "month": 6,
    },
    "Scenario 2: Strategic Finance Database Breach (APT Override Demonstration)": {
        "cves": "CVE-2023-34362 CVE-2023-35036",
        "vertical": "52",
        "asset": "S - Database",
        "actions": ["hacking", "malware", "misuse"],
        "action_count": 5,
        "month": 7,
    },
    "Scenario 3: 2026 Unseen Grid Zero-Day Exploitation (ICS Target)": {
        "cves": "CVE-2026-99999",
        "vertical": "22",
        "asset": "S - ICS",
        "actions": ["malware"],
        "action_count": 1,
        "month": 11,
    },
    "Scenario 4: Healthcare Phishing & Web Credential Theft": {
        "cves": "",
        "vertical": "62",
        "asset": "S - Web application",
        "actions": ["hacking"],
        "action_count": 2,
        "month": 3,
    },
    "Scenario 5: Custom Cyber Defense Simulation": {
        "cves": "",
        "vertical": "51",
        "asset": "S - Web application",
        "actions": ["hacking"],
        "action_count": 1,
        "month": 1,
    }
}


def main():
    # Load pipeline
    with st.spinner("Initializing KALADRISHTI Neural & Routing Weights..."):
        try:
            pipeline = get_pipeline()
        except Exception as e:
            st.error(f"Failed to initialize KALADRISHTI pipeline: {e}")
            return

    # Header section
    st.markdown("""
    <div style="border-bottom: 1px solid #1E293B; padding-bottom: 12px; margin-bottom: 20px;">
        <h1 class="shield-header" style="color: #00FF66; margin-bottom: 4px;">
            🛡️ PROJECT KALADRISHTI
        </h1>
        <p style="color: #94A3B8; font-size: 1.05rem; margin: 0;">
            <strong>Multi-Dimensional Cyber Threat Horizon Forecasting Shield</strong> — 
            Dual-Stage Multi-Task Attribution, Unsupervised GMM Behavioral Gating & Horizon Forecasting
        </p>
        <div style="margin-top: 8px; display: flex; gap: 15px; font-size: 0.85rem; color: #64748B;">
            <span>⚡ CPU-Optimized Inference</span>
            <span>🔒 Zero-Leakage 2021–2026 Temporal Holdout</span>
            <span>🎯 Homoscedastic Multi-Task Loss</span>
            <span>🧭 Hybrid GMM Routing Gate</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar: Scenario Parameters
    with st.sidebar:
        st.header("⚡ Scenario Controller")
        preset_choice = st.selectbox("Load Scenario Preset", list(PRESETS.keys()), index=0)
        preset_data = PRESETS[preset_choice]

        st.markdown("---")
        st.subheader("Incident Telemetry")

        cve_text = st.text_area(
            "CVE Identifiers (Space or comma-separated)",
            value=preset_data["cves"],
            help="Strategy B tokenizes CVEs with regex (CVE-YYYY-NNNN+). Any unindexed or future vulnerability maps to <UNK_ZERO_DAY>."
        )

        # Highlight detected CVEs
        extracted_cves = re.findall(r"CVE-\d{4}-\d{4,7}", cve_text, re.IGNORECASE)
        if extracted_cves:
            st.caption(f"✓ Detected {len(extracted_cves)} CVE(s): `{', '.join(extracted_cves)}`")
        else:
            st.caption("ℹ️ No specific CVE provided (Evaluates general attack surface context).")

        # Victim Vertical (NAICS)
        vertical_options = list(pipeline.vertical_vocab.keys())
        vertical_labels = [f"{v} — {NAICS_DESCRIPTIONS.get(v, 'Other')}" for v in vertical_options]
        default_vert_idx = vertical_options.index(preset_data["vertical"]) if preset_data["vertical"] in vertical_options else 0
        selected_vert_label = st.selectbox("Victim Industry Vertical (NAICS)", vertical_labels, index=default_vert_idx)
        selected_vertical = selected_vert_label.split(" — ")[0]

        # Compromised Initial Asset
        asset_options = list(pipeline.asset_vocab.keys())
        default_asset_idx = asset_options.index(preset_data["asset"]) if preset_data["asset"] in asset_options else 0
        selected_asset = st.selectbox("Compromised Asset Class", asset_options, index=default_asset_idx)

        # Action varieties
        action_options = list(pipeline.action_vocab.keys())
        default_actions = [a for a in preset_data["actions"] if a in action_options]
        selected_actions = st.multiselect("Action Varieties Involved", action_options, default=default_actions if default_actions else ["hacking"])
        if not selected_actions:
            selected_actions = ["hacking"]

        # Action complexity slider (multi-vector complexity)
        action_count = st.slider(
            "Multi-Action Operational Depth",
            min_value=1,
            max_value=5,
            value=preset_data["action_count"],
            help="Represents incident attack chain complexity (e.g. initial access + malware drop + privilege escalation)."
        )

        # Month slider
        month = st.slider("Incident Calendar Month", min_value=1, max_value=12, value=preset_data["month"])

        execute_btn = st.button("🚀 Run KALADRISHTI Shield", type="primary", **CONTAINER_WIDTH)

    # Run Prediction
    prediction = pipeline.predict(
        cve_input=cve_text,
        vertical_code=selected_vertical,
        asset_name=selected_asset,
        action_name=selected_actions,
        action_count=action_count,
        month=month,
        top_k=5
    )

    # Main Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Live Incident & Horizon Shield",
        "📊 2026 Temporal Evaluation",
        "🔍 Teacher-Forcing Diagnostics",
        "📐 System Architecture & Specs"
    ])

    with tab1:
        # Top Metric Banner
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.metric("Predicted Threat Actor", prediction["stage1"]["predicted_actor"])
        with m_col2:
            st.metric("Actor Confidence", f"{prediction['stage1']['actor_confidence']:.1%}")
        with m_col3:
            st.metric("Assigned Route", prediction["gmm_routing"]["assigned_route"])
        with m_col4:
            st.metric("GMM APT Probability", f"{prediction['gmm_routing']['gmm_apt_prob']:.1%}")

        st.markdown("---")

        # Section 1: GMM Routing Gateway Decision
        st.subheader("🧭 Phase 4: Hybrid GMM Routing Gate")
        route = prediction["gmm_routing"]["assigned_route"]
        reason = prediction["gmm_routing"]["routing_reason"]
        badge = prediction["gmm_routing"]["route_badge"]
        apt_p = prediction["gmm_routing"]["gmm_apt_prob"]

        if route == "Route_A":
            st.markdown(f"""
            <div class="route-a-box">
                <h4 style="color: #EF4444; margin-top: 0;">🚨 {badge}</h4>
                <p style="margin-bottom: 4px; color: #E2E8F0;">
                    <strong>Routing Reason:</strong> <code>{reason}</code> | 
                    <strong>GMM APT Score:</strong> {apt_p:.1%} (>= 65% Confidence Override Floor)
                </p>
                <p style="margin: 0; color: #94A3B8; font-size: 0.9rem;">
                    <strong>Operational Directive:</strong> Incident exhibits high-velocity multi-exploit concurrency, high-tier persistence/privilege-escalation TTPs, or high-value infrastructure targeting. Delegated to <strong>Route A Engine</strong> to forecast downstream <em>Strategic Asset Compromise Targets</em>.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="route-b-box">
                <h4 style="color: #0EA5E9; margin-top: 0;">🌐 {badge}</h4>
                <p style="margin-bottom: 4px; color: #E2E8F0;">
                    <strong>Routing Reason:</strong> <code>{reason}</code> | 
                    <strong>GMM APT Score:</strong> {apt_p:.1%} (< 65% Threshold)
                </p>
                <p style="margin: 0; color: #94A3B8; font-size: 0.9rem;">
                    <strong>Operational Directive:</strong> Incident exhibits opportunistic automated scanning, credential stuffing, or broad initial-access exploitation. Delegated to <strong>Route B Engine</strong> to forecast <em>Cross-Vertical Attack Surface Spillover Exposure</em>.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # 3D Behavioral Features Visualizer
        b_col1, b_col2 = st.columns([1, 1])
        with b_col1:
            st.markdown("##### 3D Behavioral Gating Indicators")
            behav_df = pd.DataFrame({
                "Indicator": [
                    "Operational Velocity (CVE + Multi-Action)",
                    "TTP Difficulty Tier (Weighted ATT&CK)",
                    "Commercial Asset Valuation"
                ],
                "Raw Value": [
                    prediction["gmm_routing"]["operational_velocity"],
                    prediction["gmm_routing"]["ttp_difficulty_tier"],
                    prediction["gmm_routing"]["commercial_valuation"]
                ]
            })
            fig_behav = px.bar(
                behav_df,
                x="Raw Value",
                y="Indicator",
                orientation="h",
                color="Raw Value",
                color_continuous_scale="Viridis",
                range_x=[0, 1.0],
                text_auto=".2f"
            )
            fig_behav.update_layout(
                paper_bgcolor="#131C2E",
                plot_bgcolor="#131C2E",
                font_color="#E2E8F0",
                height=220,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_behav, **CONTAINER_WIDTH)

        with b_col2:
            st.markdown("##### Stage 1 Unified Latent Representation ($X_1$)")
            st.markdown(f"""
            <div class="metric-card" style="height: 220px; display: flex; flex-direction: column; justify-content: center;">
                <p style="margin: 4px 0;"><strong>Vector Dimension:</strong> <code>{prediction['stage1']['x1_shape']}</code> (40 Continuous Float32)</p>
                <p style="margin: 4px 0;"><strong>Euclidean Norm ||X₁||₂:</strong> <code>{prediction['stage1']['x1_norm']:.4f}</code></p>
                <p style="margin: 4px 0;"><strong>Composition:</strong> 32-dim Strategy B Pooled CVE Embedding + 8-dim Projected Context</p>
                <p style="margin: 4px 0;"><strong>Enriched X₂ Dimension:</strong> <code>{prediction['stage2']['x2_shape']}</code> (40 + 27 Actor + 21 MITRE = 88)</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Section 2: Stage 2 Horizon Forecast
        st.subheader("🔮 Stage 2: Dual-Engine Horizon Forecasting")
        st.markdown(f"**Target Objective:** `{prediction['stage2']['forecast_target_type']}`")

        top_f = prediction["stage2"]["top_forecasts"]
        f_df = pd.DataFrame(top_f)
        f_df["Probability (%)"] = (f_df["probability"] * 100).round(2)

        fig_s2 = px.bar(
            f_df,
            x="Probability (%)",
            y="target_label",
            orientation="h",
            text="Probability (%)",
            color="Probability (%)",
            color_continuous_scale="Reds" if route == "Route_A" else "Blues",
            range_x=[0, max(100, f_df["Probability (%)"].max() + 10)]
        )
        fig_s2.update_layout(
            paper_bgcolor="#131C2E",
            plot_bgcolor="#131C2E",
            font_color="#E2E8F0",
            yaxis_title="",
            height=280,
            margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_s2, **CONTAINER_WIDTH)

        st.markdown("---")

        # Section 3: Stage 1 Deep Attribution & MITRE TTP Profile
        st.subheader("🕵️ Stage 1: Threat Actor Attribution & MITRE ATT&CK Matrix")
        s1_col1, s1_col2 = st.columns([1, 1])

        with s1_col1:
            st.markdown("##### Top-5 Candidate Threat Actors")
            actor_df = pd.DataFrame(prediction["stage1"]["ranked_actors"])
            actor_df["Probability (%)"] = (actor_df["probability"] * 100).round(2)
            fig_actor = px.bar(
                actor_df,
                x="Probability (%)",
                y="actor",
                orientation="h",
                text="Probability (%)",
                color="Probability (%)",
                color_continuous_scale="Tealgrn"
            )
            fig_actor.update_layout(
                paper_bgcolor="#131C2E",
                plot_bgcolor="#131C2E",
                font_color="#E2E8F0",
                yaxis_title="",
                height=260,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_actor, **CONTAINER_WIDTH)

        with s1_col2:
            st.markdown("##### Activated MITRE ATT&CK Techniques (v24.11)")
            ttps = prediction["stage1"]["active_ttps"]
            ttp_df = pd.DataFrame(ttps[:8])
            ttp_df["Confidence (%)"] = (ttp_df["probability"] * 100).round(1)
            ttp_df["Label"] = ttp_df["technique_id"] + " — " + ttp_df["technique_name"]

            fig_ttp = px.bar(
                ttp_df,
                x="Confidence (%)",
                y="Label",
                orientation="h",
                text="Confidence (%)",
                color="is_high_tier",
                color_discrete_map={True: "#EF4444", False: "#3B82F6"}
            )
            fig_ttp.update_layout(
                paper_bgcolor="#131C2E",
                plot_bgcolor="#131C2E",
                font_color="#E2E8F0",
                yaxis_title="",
                showlegend=False,
                height=260,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_ttp, **CONTAINER_WIDTH)
            st.caption("🔴 Red: High-Tier TTP (Persistence/PrivEsc/C2) | 🔵 Blue: Standard Exploitation Technique")

    # Tab 2: 2026 Temporal Evaluation Benchmarks
    with tab2:
        st.subheader("📊 2026 Temporal Holdout Evaluation Results")
        st.markdown("""
        In accordance with the zero-leakage validation protocol, the 2026 incident cohort was **strictly quarantined** during all training, loss calculation, and threshold tuning phases.
        Below are the autonomous Stage 2 horizon forecasting decisions and top-3 accuracy hits evaluated on the real-world 2026 test set:
        """)

        benchmarks = get_validation_benchmarks()
        df_2026 = benchmarks["df_2026_forecast"]

        if not df_2026.empty:
            # Summary metrics
            top3_acc = df_2026["top3_hit"].mean() * 100
            avg_conf = df_2026["top1_conf"].mean() * 100
            total_cases = len(df_2026)

            b_m1, b_m2, b_m3 = st.columns(3)
            with b_m1:
                st.metric("Total 2026 Test Incidents", total_cases)
            with b_m2:
                st.metric("Top-3 Target Hit Rate", f"{top3_acc:.1f}%")
            with b_m3:
                st.metric("Mean Top-1 Forecast Confidence", f"{avg_conf:.1f}%")

            # Format top-3 hit column using Pandas 2.1+ Styler.map (with fallback for legacy versions)
            styler = df_2026.style
            map_func = getattr(styler, "map", getattr(styler, "applymap", None))
            styled_df = map_func(
                lambda v: "background-color: rgba(34, 197, 94, 0.25); color: #86EFAC;" if v is True
                else ("background-color: rgba(239, 68, 68, 0.25); color: #FCA5A5;" if v is False else ""),
                subset=["top3_hit"]
            )
            st.dataframe(styled_df, height=300, **CONTAINER_WIDTH)
        else:
            st.info("2026 validation benchmark table not populated in artifact.")

    # Tab 3: Teacher-Forcing Diagnostics
    with tab3:
        st.subheader("🔍 Phase 6: Teacher-Forcing Intervention Diagnostics")
        st.markdown("""
        During Stage 2 training (2021–2025 corpus), ground-truth targets were dynamically injected whenever Stage 1 produced an attribution error or TTP mismatch.
        This design prevents cascading compounding errors during early training epochs while enabling pure autonomous inference on unseen future incidents.
        """)

        benchmarks = get_validation_benchmarks()
        df_errors = benchmarks["train_s1_errors"]

        if not df_errors.empty:
            e_col1, e_col2, e_col3 = st.columns(3)
            with e_col1:
                st.metric("Logged Interventions (2021-2025)", len(df_errors))
            with e_col2:
                st.metric("Actor Mismatch Interventions", int(df_errors["actor_mismatch"].sum()))
            with e_col3:
                st.metric("TTP Mismatch Interventions", int(df_errors["ttp_mismatch"].sum()))

            st.dataframe(df_errors.head(100), height=350, **CONTAINER_WIDTH)
            st.caption("Showing first 100 logged teacher-forcing coordinates.")
        else:
            st.info("Teacher-forcing log data not found.")

    # Tab 4: System Architecture & Specs
    with tab4:
        st.subheader("📐 System Architecture & Specifications")
        st.markdown(r"""
        ### End-to-End 6-Phase Pipeline Specification

        ```text
        [Raw Telemetry] -> [Phase 1: VCDB & MITRE & NVD Parsing]
                                    |
                                    v
                           [Phase 2: Strategy B Tokenization]
                             (pad=0, unk_zero_day=1, max_len=8)
                                    |
                                    v
                           [Phase 3: Stage 1 Multi-Task Net]
                             - cve_emb (32) + Context (8) = X1 (40)
                             - Shared Dense (256 -> 128)
                             - Homoscedastic Loss (Actor Logits + MITRE Logits)
                                    |
                                    v
                           [Phase 4: Hybrid GMM Routing Gate]
                             - Primary Gate: VCDB Nation-State APT Registry (>= 50% conf)
                             - Secondary Gate: 3D Behavioral Indicators (Op Velocity, TTP Tier, Commercial Val)
                             - GMM Posterior Prob >= 65% Floor
                                    |
                    +---------------+---------------+
                    |                               |
                    v                               v
             [ROUTE A ENGINE]                [ROUTE B ENGINE]
          (Strategic APT Targets)        (Opportunistic Attack Surface)
          X2 in R^88 -> 21 Assets        X2 in R^88 -> 21 Verticals
        ```

        #### Key Engineering Theorems Implemented:
        1. **Zero-Leakage Guarantee:** Models trained strictly on $\le 2025$ data. The 2026 test partition is untouched until final evaluation.
        2. **Strategy B Alphanumeric Embedding:** Eliminates multi-label binarizer sparsity and prevents zero-day dropout. Unindexed CVEs map smoothly to `<UNK_ZERO_DAY>`.
        3. **Homoscedastic Task Uncertainty Weighting:** Balances the cross-entropy loss of 27-class actor attribution against the binary cross-entropy of 21-label MITRE technique activations automatically via learnable noise parameters $\sigma_1, \sigma_2$.
        4. **GMM Behavioral Gating (65% Floor):** Prevents sophisticated APT campaigns with novel aliases from slipping through as low-priority automated scans.
        """)

    # Footer
    st.markdown("""
    <div style="border-top: 1px solid #1E293B; margin-top: 40px; padding-top: 15px; text-align: center; color: #64748B; font-size: 0.85rem;">
        Project KALADRISHTI — Multi-Dimensional Cyber Threat Horizon Forecasting Shield | Developed for GitHub & Hugging Face Spaces
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
