"""Project KALADRISHTI: Multi-Dimensional Cyber Threat Horizon Forecasting Shield.

Production Web Dashboard for GitHub & Hugging Face Spaces (CPU tier).
Version 2.0: Live Machine-Speed Shield with Real-Time NVD & CISA KEV Integration.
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
    predict_threat_horizon,
    predict_horizon,
    get_validation_benchmarks,
    NAICS_DESCRIPTIONS,
    HIGH_TIER_TTPS,
    KaladrishtiPipeline
)
from src.live_feeds import (
    fetch_cisa_kev_catalog,
    fetch_nvd_cve_details,
    fetch_recent_nvd_cves,
    cwe_to_mitre_hints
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
    .containment-critical {
        background: rgba(239, 68, 68, 0.15);
        border: 2px solid #EF4444;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 14px 0;
        box-shadow: 0 0 15px rgba(239, 68, 68, 0.25);
    }
    .containment-high {
        background: rgba(245, 158, 11, 0.15);
        border: 2px solid #F59E0B;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 14px 0;
    }
    .containment-std {
        background: rgba(59, 130, 246, 0.12);
        border: 1px solid #3B82F6;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 14px 0;
    }
    .live-hud-card {
        background: #0D1526;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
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
    .badge-kev-active {
        background-color: #DC2626;
        color: white;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.85rem;
        display: inline-block;
    }
    .badge-kev-none {
        background-color: #1E293B;
        color: #94A3B8;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .cwe-pill {
        background-color: #1E293B;
        color: #38BDF8;
        border: 1px solid #334155;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin-right: 6px;
        display: inline-block;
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
            🛡️ PROJECT KALADRISHTI v2.0
        </h1>
        <p style="color: #94A3B8; font-size: 1.05rem; margin: 0;">
            <strong>Live Machine-Speed Cyber Threat Horizon Forecasting Shield</strong> — 
            Dual-Stage Neural Attribution, CISA KEV & NVD 2.0 Telemetry, Sub-10h Containment Clock & Behavioral Override
        </p>
        <div style="margin-top: 8px; display: flex; flex-wrap: wrap; gap: 15px; font-size: 0.85rem; color: #64748B;">
            <span>⚡ CPU-Optimized Inference</span>
            <span>📡 Live CISA KEV + NIST NVD 2.0</span>
            <span>⏱️ Machine-Speed Containment Clock (&lt;10h)</span>
            <span>🧭 Hybrid GMM Routing Gate (&ge;65% Floor)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar: Mode Selector & Telemetry Parameters
    with st.sidebar:
        st.header("⚡ Incident Controller")

        mode = st.radio(
            "Telemetry Input Mode",
            [
                "🎯 Curated Presets",
                "📡 Live CISA KEV / Recent NVD Feed",
                "🔍 Custom CVE & Live Lookup"
            ],
            index=0
        )

        st.markdown("---")

        cve_text = ""
        live_telemetry_obj = None
        enable_live_feed = True

        if mode == "🎯 Curated Presets":
            preset_choice = st.selectbox("Load Scenario Preset", list(PRESETS.keys()), index=0)
            preset_data = PRESETS[preset_choice]
            cve_text = preset_data["cves"]
            def_vertical = preset_data["vertical"]
            def_asset = preset_data["asset"]
            def_actions = preset_data["actions"]
            def_count = preset_data["action_count"]
            def_month = preset_data["month"]

            enable_live_feed = st.checkbox(
                "Fetch Live NVD & CISA KEV for Preset CVE",
                value=bool(cve_text),
                help="Queries NIST NVD 2.0 and CISA KEV live API for CVSS metrics, attack vector, and active weaponization status."
            )

        elif mode == "📡 Live CISA KEV / Recent NVD Feed":
            st.subheader("Live Actively Exploited Threats")
            with st.spinner("Fetching active KEV vulnerabilities..."):
                recent_cves = fetch_recent_nvd_cves(limit=12)

            feed_options = []
            for r in recent_cves:
                cid = r.get("cve_id", "CVE")
                score = r.get("cvss_score", 7.5)
                desc = r.get("description", "")[:50] + "..." if len(r.get("description", "")) > 50 else r.get("description", "")
                feed_options.append(f"{cid} (CVSS {score} | {desc})")

            selected_feed = st.selectbox("Select Actively Exploited CVE", feed_options, index=0)
            selected_cve_id = selected_feed.split(" ")[0]
            cve_text = selected_cve_id

            # Smart defaults based on vulnerability
            def_vertical = "51" if "PAN-OS" in selected_feed or "MOVEit" not in selected_feed else "52"
            def_asset = "S - Web application"
            def_actions = ["hacking", "malware"]
            def_count = 3
            def_month = 6
            enable_live_feed = True

        else:  # Custom CVE & Live Lookup
            st.subheader("Custom Telemetry & CVE Target")
            cve_text = st.text_input(
                "Target CVE ID(s)",
                value="CVE-2024-3400",
                help="Enter any CVE ID (e.g. CVE-2024-3400, CVE-2023-34362, or unindexed zero-day CVE-2026-99999)."
            )
            enable_live_feed = st.checkbox("Fetch Live NVD & CISA KEV Telemetry", value=True)
            def_vertical = "52"
            def_asset = "S - Web application"
            def_actions = ["hacking"]
            def_count = 2
            def_month = 11

        # Incident Context Form
        st.markdown("---")
        st.subheader("Incident Demographics")

        # Highlight detected CVEs
        extracted_cves = re.findall(r"CVE-\d{4}-\d{4,7}", cve_text, re.IGNORECASE)
        if extracted_cves:
            st.caption(f"✓ Detected {len(extracted_cves)} CVE(s): `{', '.join(extracted_cves)}`")
        else:
            st.caption("ℹ️ No specific CVE provided (Evaluates general attack surface context).")

        # Victim Vertical (NAICS)
        vertical_options = list(pipeline.vertical_vocab.keys())
        vertical_labels = [f"{v} — {NAICS_DESCRIPTIONS.get(v, 'Other')}" for v in vertical_options]
        default_vert_idx = vertical_options.index(def_vertical) if def_vertical in vertical_options else 0
        selected_vert_label = st.selectbox("Victim Industry Vertical (NAICS)", vertical_labels, index=default_vert_idx)
        selected_vertical = selected_vert_label.split(" — ")[0]

        # Compromised Initial Asset
        asset_options = list(pipeline.asset_vocab.keys())
        default_asset_idx = asset_options.index(def_asset) if def_asset in asset_options else 0
        selected_asset = st.selectbox("Compromised Asset Class", asset_options, index=default_asset_idx)

        # Action varieties
        action_options = list(pipeline.action_vocab.keys())
        default_actions_clean = [a for a in def_actions if a in action_options]
        selected_actions = st.multiselect("Action Varieties Involved", action_options, default=default_actions_clean if default_actions_clean else ["hacking"])
        if not selected_actions:
            selected_actions = ["hacking"]

        # Action complexity slider (multi-vector complexity)
        action_count = st.slider(
            "Multi-Action Operational Depth",
            min_value=1,
            max_value=5,
            value=def_count,
            help="Represents incident attack chain complexity (e.g. initial access + malware drop + privilege escalation)."
        )

        # Month slider
        month = st.slider("Incident Calendar Month", min_value=1, max_value=12, value=def_month)

        execute_btn = st.button("🚀 Run KALADRISHTI Shield", type="primary", **CONTAINER_WIDTH)

    # Fetch live telemetry if enabled and CVE is detected
    if enable_live_feed and extracted_cves:
        primary_cve = extracted_cves[0]
        with st.spinner(f"Querying CISA KEV & NIST NVD for {primary_cve}..."):
            live_telemetry_obj = fetch_nvd_cve_details(primary_cve)

    # Run Prediction
    prediction = pipeline.predict(
        cve_input=cve_text,
        vertical_code=selected_vertical,
        asset_name=selected_asset,
        action_name=selected_actions,
        action_count=action_count,
        month=month,
        top_k=5,
        live_telemetry=live_telemetry_obj
    )

    # Main Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Live Incident & Horizon Shield",
        "📊 2026 Temporal Evaluation",
        "🔍 Teacher-Forcing Diagnostics",
        "📐 System Architecture & Specs"
    ])

    with tab1:
        # Live Telemetry HUD Banner (if live telemetry was fetched)
        if live_telemetry_obj:
            cvss = live_telemetry_obj.get("cvss_score", 7.5)
            severity = live_telemetry_obj.get("cvss_severity", "HIGH")
            vector = live_telemetry_obj.get("attack_vector", "NETWORK")
            is_kev = live_telemetry_obj.get("is_cisa_kev", False)
            ransomware = live_telemetry_obj.get("kev_ransomware_use", "None")
            cwes = live_telemetry_obj.get("cwe_ids", [])
            mitre_hints = live_telemetry_obj.get("mitre_hints", [])

            hud_border = "#EF4444" if (is_kev or cvss >= 9.0) else ("#F59E0B" if cvss >= 7.5 else "#3B82F6")
            st.markdown(f"""
            <div class="live-hud-card" style="border-left: 5px solid {hud_border};">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div>
                        <strong style="color: #00FF66; font-size: 1.05rem;">📡 LIVE THREAT INTELLIGENCE HUD:</strong> 
                        <span style="color: #E2E8F0; font-weight: bold; margin-left: 6px;">{live_telemetry_obj.get('cve_id')}</span>
                        <span style="color: #64748B; font-size: 0.85rem; margin-left: 8px;">(Source: {prediction['behavioral_fingerprint']['telemetry_source']})</span>
                    </div>
                    <div>
                        {'<span class="badge-kev-active">🚨 CISA KEV ACTIVE</span>' if is_kev else '<span class="badge-kev-none">✓ Not in CISA KEV</span>'}
                    </div>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 10px;">
                    <div>
                        <small style="color: #94A3B8;">CVSS BASE METRIC:</small><br>
                        <strong style="color: {'#EF4444' if cvss>=9.0 else ('#F59E0B' if cvss>=7.0 else '#38BDF8')}; font-size: 1.1rem;">
                            {cvss} {severity}
                        </strong>
                    </div>
                    <div>
                        <small style="color: #94A3B8;">EXPLOIT ATTACK VECTOR:</small><br>
                        <strong style="color: #E2E8F0; font-size: 1.05rem;">🌐 {vector}</strong>
                    </div>
                    <div>
                        <small style="color: #94A3B8;">RANSOMWARE EXTORTION USE:</small><br>
                        <strong style="color: {'#EF4444' if ransomware != 'None' else '#94A3B8'}; font-size: 1.05rem;">
                            {ransomware}
                        </strong>
                    </div>
                    <div>
                        <small style="color: #94A3B8;">WEAKNESS ENUMERATIONS:</small><br>
                        {''.join([f'<span class="cwe-pill">{c}</span>' for c in cwes]) if cwes else '<span style="color: #64748B;">None</span>'}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Machine-Speed Containment Clock & Behavioral Override Card
        ch = prediction.get("containment_horizon", {})
        clevel = ch.get("level", "STANDARD")
        cwindow = ch.get("window", "7–15 Days")
        cassess = ch.get("assessment", "")
        crationale = ch.get("rationale", "")
        assigned_route = prediction.get("gmm_routing", {}).get("assigned_route", "")
        routing_reason = prediction.get("gmm_routing", {}).get("routing_reason", "")
        override_active = (
            assigned_route == "Route_A"
            and any(term in routing_reason for term in ["Elevated", "Override"])
        )

        containment_class = "containment-critical" if clevel == "CRITICAL" else ("containment-high" if clevel == "HIGH" else "containment-std")
        containment_color = "#EF4444" if clevel == "CRITICAL" else ("#F59E0B" if clevel == "HIGH" else "#3B82F6")

        st.markdown(f"""
        <div class="{containment_class}">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <h3 style="color: {containment_color}; margin: 0; font-family: 'Courier New', monospace;">
                    ⏱️ CONTAINMENT HORIZON CLOCK: {cwindow.upper()}
                </h3>
                <span style="background: {containment_color}; color: white; padding: 3px 10px; border-radius: 4px; font-weight: bold; font-size: 0.8rem;">
                    {clevel} PRIORITY
                </span>
            </div>
            <p style="color: #E2E8F0; margin: 4px 0 8px 0; font-size: 0.95rem;">
                <strong>Tactical Window:</strong> {cassess}
            </p>
            <p style="color: #94A3B8; margin: 0; font-size: 0.88rem;">
                <strong>Containment Directive:</strong> {crationale}
            </p>
            {'''<div style="margin-top: 10px; padding-top: 8px; border-top: 1px dashed rgba(239,68,68,0.4); color: #FCA5A5; font-size: 0.85rem;">
                ⚡ <strong>Behavioral Fingerprint Override Active:</strong> Live weaponization velocity elevated this incident from baseline surface scanning directly into <strong>Route A Strategic Tradecraft Routing</strong>.
            </div>''' if override_active else ''}
        </div>
        """, unsafe_allow_html=True)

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
                    <strong>Operational Directive:</strong> Incident exhibits high-velocity multi-exploit concurrency, high-tier persistence/privilege-escalation TTPs, or active KEV weaponization. Delegated to <strong>Route A Engine</strong> to forecast downstream <em>Strategic Asset Compromise Targets</em>.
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
            st.markdown("##### 3D Behavioral Gating Indicators (Scaled)")
            behav_df = pd.DataFrame({
                "Indicator": [
                    "Operational Velocity (Live Boosted)",
                    "TTP Difficulty Tier (Weighted ATT&CK)",
                    "Commercial Asset Valuation"
                ],
                "Value": [
                    prediction["gmm_routing"]["operational_velocity"],
                    prediction["gmm_routing"]["ttp_difficulty_tier"],
                    prediction["gmm_routing"]["commercial_valuation"]
                ]
            })
            fig_behav = px.bar(
                behav_df,
                x="Value",
                y="Indicator",
                orientation="h",
                color="Value",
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
            st.markdown("##### Activated MITRE ATT&CK Techniques (Neural + Live Weakness Mapped)")
            ttps = prediction["stage1"]["active_ttps"]
            ttp_df = pd.DataFrame(ttps[:8])
            ttp_df["Confidence (%)"] = (ttp_df["probability"] * 100).round(1)

            # Cross-reference live weakness mapped hints
            live_hints_ids = {h["technique_id"] for h in prediction["behavioral_fingerprint"].get("mitre_hints", [])}
            ttp_df["Live_CWE_Match"] = ttp_df["technique_id"].isin(live_hints_ids)
            ttp_df["Label"] = ttp_df.apply(
                lambda r: f"⚡ {r['technique_id']} — {r['technique_name']} [Live CWE]" if r["Live_CWE_Match"] else f"{r['technique_id']} — {r['technique_name']}",
                axis=1
            )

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
            st.caption("🔴 Red: High-Tier TTP (Persistence/PrivEsc/C2) | 🔵 Blue: Standard Exploitation | ⚡ Live CWE: Deterministic NVD Match")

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
        st.subheader("📐 System Architecture & v2.0 Specifications")
        st.markdown(r"""
        ### End-to-End Live Machine-Speed Shield Architecture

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

        #### Key v2.0 Engineering Breakthroughs:
        1. **Live Weaponization Elevation:** By feeding real-time CISA KEV and NVD CVSS metrics into the Phase 4 behavioral extractor, novel `<UNK_ZERO_DAY>` threats with active weaponization are dynamically elevated to Route A strategic defense routing—even before threat actor identity is confirmed.
        2. **Sub-10h Containment Clock:** Operationalizes AI-accelerated defense timelines, distinguishing automated machine-speed exploits from standard patching cycles.
        3. **Deterministic CWE-to-MITRE Hints:** Merges deterministic vulnerability taxonomies (CWE) with statistical neural predictions for enhanced explainability.
        4. **Zero-Retraining Principle:** All v2.0 capabilities are realized purely through architectural telemetry coupling, preserving 100% of the verified weights and zero-leakage training guarantees.
        """)

    # Footer
    st.markdown("""
    <div style="border-top: 1px solid #1E293B; margin-top: 40px; padding-top: 15px; text-align: center; color: #64748B; font-size: 0.85rem;">
        Project KALADRISHTI v2.0 — Live Machine-Speed Cyber Threat Horizon Forecasting Shield | Developed for GitHub & Hugging Face Spaces
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
