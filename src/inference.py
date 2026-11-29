"""Project KALADRISHTI Inference Engine.

End-to-end CPU-optimized inference pipeline implementing:
1. Strategy B Variable-Length CVE Tokenization with Regex & <UNK_ZERO_DAY> Fallback.
2. Stage 1 Multi-Task Inference (Attribution + MITRE TTPs + X1 Latent Context).
3. Hybrid Routing Gate (VCDB APT Registry + 3D Behavioral Indicators + GMM >= 65% Floor).
4. Stage 2 Dual Horizon Forecasting (Route A Strategic Destination vs Route B Attack Surface).
5. Benchmark & Diagnostics Data Exposer.
"""

import os
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Suppress sklearn unpickling version warnings across minor releases
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from sklearn.base import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

from .models import Stage1MultiTaskNet, Stage2ForecastEngine

# NAICS 2-Digit Industry Sector Descriptions
NAICS_DESCRIPTIONS: Dict[str, str] = {
    "22": "Utilities (Energy, Electric Power, Water, Natural Gas)",
    "31": "Manufacturing (Food, Textiles, Apparel, Leather)",
    "32": "Manufacturing (Wood, Paper, Chemicals, Plastics, Refining)",
    "33": "Manufacturing (Metals, Machinery, Electronics, Defense, Aerospace)",
    "42": "Wholesale Trade (B2B Supply Chains, Durable/Nondurable Goods)",
    "44": "Retail Trade (Motor Vehicles, Electronics, Building Materials)",
    "45": "Retail Trade (Department Stores, E-Commerce, General Merchandise)",
    "48": "Transportation (Air, Rail, Water, Truck, Pipeline Transport)",
    "49": "Transportation & Warehousing (Postal, Couriers, Storage Facilities)",
    "51": "Information (Telecommunications, Cloud, Software, Data Processing, Media)",
    "52": "Finance & Insurance (Commercial Banking, Securities, Insurance Carriers)",
    "53": "Real Estate, Rental & Leasing",
    "54": "Professional, Scientific & Technical Services (Legal, Defense Consulting, IT)",
    "56": "Administrative, Support & Waste Management (Managed Security, Facility Ops)",
    "61": "Educational Services (Universities, Research Institutes, Schools)",
    "62": "Healthcare & Social Assistance (Hospitals, Clinics, Bio-Medical Labs)",
    "71": "Arts, Entertainment & Recreation",
    "72": "Accommodation & Food Services (Hotels, Dining)",
    "81": "Other Services (Repair, Maintenance, Religious/Civic Organizations)",
    "92": "Public Administration (Government, Homeland Security, Municipal Defense)",
    "99": "Unclassified / Cross-Sector Operations",
}

# VCDB APT Keywords for Primary Rule-Based Gate (exact 2021-2025 VCDB registry)
APT_KEYWORDS: List[str] = [
    "apt", "lazarus", "cozy", "fancy", "sandworm", "volt", "salt", "flax",
    "hafnium", "nobelium", "turla", "kimsuky", "muddywater", "oilrig",
    "equation", "winnti", "mustang", "gamaredon", "unc", "fin", "nation", "state"
]

# High-Tier MITRE TTPs (Persistence, Privilege Escalation, C2, Exfiltration)
HIGH_TIER_TTPS = {
    "T1068", "T1098", "T1505", "T1547", "T1053", "T1071", "T1573", "T1041", "T1567", "T1210"
}

# Strategic NAICS Vertical Valuation (Critical Infrastructure, Finance, Defense, Healthcare)
HIGH_VALUE_VERTICALS: Dict[str, float] = {
    "52": 1.00,  # Finance & Insurance
    "92": 1.00,  # Public Administration / Defense
    "22": 0.95,  # Utilities / Grid
    "62": 0.90,  # Healthcare & Bio
    "51": 0.85,  # Information / Tech
    "54": 0.85,  # Defense / Scientific Services
    "31": 0.80,  # Manufacturing (Tier 1)
    "32": 0.80,  # Manufacturing (Tier 2)
    "33": 0.80,  # Manufacturing (Aerospace, Defense, Electronics)
}


class KaladrishtiPipeline:
    """Production Inference Pipeline for Project KALADRISHTI."""

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir
        self.device = torch.device("cpu")
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load all serialized checkpoints and models onto CPU."""
        p2_path = os.path.join(self.artifacts_dir, "kaladrishti_phase2_artifacts.pt")
        s1_path = os.path.join(self.artifacts_dir, "stage1_kaladrishti_best.pt")
        p4_path = os.path.join(self.artifacts_dir, "phase4_routed_outputs.pt")
        s2_path = os.path.join(self.artifacts_dir, "kaladrishti_stage2_final.pt")

        for p in [p2_path, s1_path, p4_path, s2_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing required KALADRISHTI artifact: {p}")

        # 1. Phase 2 Artifacts & Vocabularies
        p2 = torch.load(p2_path, map_location=self.device, weights_only=False)
        self.cve_vocab: Dict[str, int] = p2["cve_vocab"]
        self.actor_vocab: Dict[str, int] = p2["actor_vocab"]
        self.mitre_vocab: Dict[str, int] = p2["mitre_vocab"]
        self.vertical_vocab: Dict[str, int] = p2["vertical_vocab"]
        self.asset_vocab: Dict[str, int] = p2["asset_vocab"]
        self.action_vocab: Dict[str, int] = p2["action_vocab"]
        self.valid_mitre_names: Dict[str, str] = p2.get("valid_mitre_names", {})

        # Inverse Lookups
        self.inv_actor_vocab = {v: k for k, v in self.actor_vocab.items()}
        self.inv_vertical_vocab = {v: k for k, v in self.vertical_vocab.items()}
        self.inv_asset_vocab = {v: k for k, v in self.asset_vocab.items()}
        self.inv_action_vocab = {v: k for k, v in self.action_vocab.items()}
        self.inv_mitre_vocab = {v: k for k, v in self.mitre_vocab.items()}

        # 2. Stage 1 Model
        self.stage1_model = Stage1MultiTaskNet(
            num_cves=len(self.cve_vocab),
            num_verticals=len(self.vertical_vocab),
            num_assets=len(self.asset_vocab),
            num_actions=len(self.action_vocab),
            num_actors=len(self.actor_vocab),
            num_mitre=len(self.mitre_vocab),
        )
        s1 = torch.load(s1_path, map_location=self.device, weights_only=False)
        self.stage1_model.load_state_dict(s1["model_state_dict"])
        self.stage1_model.eval()

        # 3. Phase 4 GMM & Scaler Gate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p4 = torch.load(p4_path, map_location=self.device, weights_only=False)
        self.scaler = p4["scaler"]
        self.gmm = p4["gmm"]
        self.apt_cluster_idx: int = int(p4["apt_cluster_idx"])

        # Precompute MITRE TTP difficulty weights
        self.ttp_weight_vec = np.array(
            [2.0 if t in HIGH_TIER_TTPS else 1.0 for t in self.mitre_vocab.keys()],
            dtype=np.float32,
        )

        # 4. Stage 2 Dual Forecast Engines
        s2 = torch.load(s2_path, map_location=self.device, weights_only=False)
        # Route A Engine (Strategic Asset Forecaster: 21 asset classes)
        self.route_a_engine = Stage2ForecastEngine(
            in_dim=88, out_classes=len(self.asset_vocab), hidden_dim=128
        )
        self.route_a_engine.load_state_dict(s2["route_a_state_dict"])
        self.route_a_engine.eval()

        # Route B Engine (Opportunistic Vertical Forecaster: 21 vertical classes)
        self.route_b_engine = Stage2ForecastEngine(
            in_dim=88, out_classes=len(self.vertical_vocab), hidden_dim=128
        )
        self.route_b_engine.load_state_dict(s2["route_b_state_dict"])
        self.route_b_engine.eval()

        # Save Benchmark Frames
        self.train_s1_errors = s2.get("train_s1_errors", pd.DataFrame())
        self.test_s1_errors = s2.get("test_s1_errors", pd.DataFrame())
        self.df_2026_forecast = s2.get("df_2026_forecast", pd.DataFrame())

    def tokenize_cves(
        self, cve_input: Union[str, List[str]], max_cve_len: int = 8
    ) -> Tuple[torch.Tensor, List[str], List[str]]:
        """Extract and tokenize CVEs using Strategy B with regex and zero-day handling.
        
        Args:
            cve_input: Raw string or list of CVE identifiers.
            max_cve_len: Sequence padding length (default 8).
            
        Returns:
            cve_tensor: LongTensor of shape [1, max_cve_len]
            extracted_cves: List of normalized uppercase CVE strings found
            zero_days: List of CVE strings mapped to <UNK_ZERO_DAY>
        """
        if isinstance(cve_input, list):
            cve_text = " ".join(cve_input)
        else:
            cve_text = str(cve_input or "")

        # Regex pattern matching standard CVE notation: CVE-YYYY-NNNN+
        extracted_cves = [
            c.upper() for c in re.findall(r"CVE-\d{4}-\d{4,7}", cve_text, re.IGNORECASE)
        ]

        tokens: List[int] = []
        zero_days: List[str] = []

        unk_zero_day_idx = self.cve_vocab.get("<UNK_ZERO_DAY>", 1)

        for cve in extracted_cves:
            if cve in self.cve_vocab:
                tokens.append(self.cve_vocab[cve])
            else:
                tokens.append(unk_zero_day_idx)
                zero_days.append(cve)

        # Pad to max_cve_len
        pad_len = max(0, max_cve_len - len(tokens))
        padded_tokens = tokens[:max_cve_len] + ([0] * pad_len)
        cve_tensor = torch.tensor([padded_tokens], dtype=torch.long)

        return cve_tensor, extracted_cves, zero_days

    def is_registry_apt(self, actor_name: str) -> bool:
        """Check if threat actor matches VCDB nation-state/APT signatures."""
        name_low = str(actor_name).lower()
        if name_low.startswith("unknown") or name_low == "<unk_actor>":
            return False
        return any(kw in name_low for kw in APT_KEYWORDS)

    def extract_behavioral_vector(
        self,
        cve_count: int,
        action_count: int,
        ttp_probs_np: np.ndarray,
        vertical_code: str,
        asset_name: str,
        live_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the 3D behavioral indicator vector and standard-scaled representation.
        
        Indicators:
          1. Operational Velocity: Concurrency, multi-action exploit velocity, and live weaponization boost.
          2. TTP Difficulty Tier: Weighted MITRE ATT&CK capability score with live CVSS/KEV elevation.
          3. Commercial Valuation: Strategic vertical + critical infrastructure asset rating.
        """
        cve_vel = float(np.clip(cve_count / 4.0, 0.0, 1.0))
        act_vel = float(np.clip(action_count / 5.0, 0.0, 1.0))
        op_velocity = 0.6 * cve_vel + 0.4 * act_vel

        # Weighted dot-product with high-tier TTP priorities
        ttp_difficulty = float((ttp_probs_np @ self.ttp_weight_vec) / self.ttp_weight_vec.sum())

        vert_val = float(HIGH_VALUE_VERTICALS.get(str(vertical_code), 0.40))
        asset_val = 1.0 if str(asset_name).startswith("S -") else 0.50
        commercial_val = float(0.65 * vert_val + 0.35 * asset_val)

        # Behavioral Fingerprinting Override (Project KALADRISHTI v2 Live Shield)
        if live_telemetry:
            cvss_score = float(live_telemetry.get("cvss_score", 0.0))
            attack_vector = str(live_telemetry.get("attack_vector", "")).upper()
            is_network = attack_vector == "NETWORK"
            is_cisa_kev = bool(live_telemetry.get("is_cisa_kev", False))
            cvss_norm = float(np.clip(cvss_score / 10.0, 0.0, 1.0))

            # Active weaponization boost on operational velocity
            # Enables novel <UNK_ZERO_DAY> CVEs with active KEV exploitation or Network CVSS>=9 to elevate to Route A
            if is_cisa_kev or (cvss_score >= 9.0 and is_network):
                op_velocity = float(np.clip(max(op_velocity + 0.50, 0.85), 0.0, 1.0))
                ttp_difficulty = float(np.clip(max(ttp_difficulty + 0.35, 0.45), 0.0, 1.0))
            elif cvss_score >= 7.5:
                weaponization_boost = 0.20 * cvss_norm if is_network else 0.10 * cvss_norm
                op_velocity = float(np.clip(op_velocity + weaponization_boost, 0.0, 1.0))
                ttp_boost = 0.15 * cvss_norm
                ttp_difficulty = float(np.clip(ttp_difficulty + ttp_boost, 0.0, 1.0))

        raw_vec = np.array([[op_velocity, ttp_difficulty, commercial_val]], dtype=np.float32)
        scaled_vec = self.scaler.transform(raw_vec)
        return raw_vec, scaled_vec

    @torch.no_grad()
    def predict(
        self,
        cve_input: Union[str, List[str]],
        vertical_code: str,
        asset_name: str,
        action_name: Union[str, List[str]],
        action_count: Optional[int] = None,
        month: int = 1,
        top_k: int = 5,
        live_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute end-to-end multi-dimensional cyber threat forecasting pipeline.
        
        Args:
            cve_input: Alphanumeric CVE text or list (e.g. "CVE-2023-34362 CVE-2023-35036").
            vertical_code: 2-digit NAICS code (e.g. "52", "22", "62").
            asset_name: VCDB asset label (e.g. "S - Web application", "S - Database").
            action_name: Primary incident action or list of action varieties (e.g. ["hacking", "malware"]).
            action_count: Explicit count of combined attack actions/tactics (defaults to len(action_name)).
            month: Incident calendar month (1-12) for cyclical temporal encoding.
            top_k: Number of ranked targets to report.
            live_telemetry: Optional live CISA KEV / NVD metrics profile for dynamic tradecraft overrides.
            
        Returns:
            Comprehensive dictionary containing Stage 1 attribution, GMM gating,
            Stage 2 forecasted targets, and containment horizon metrics.
        """
        # Resolve action variety inputs
        if isinstance(action_name, list):
            primary_action = str(action_name[0]) if len(action_name) > 0 else "hacking"
            num_actions = len(action_name) if action_count is None else action_count
        else:
            primary_action = str(action_name or "hacking")
            num_actions = 1 if action_count is None else action_count

        # Validate and map inputs
        vert_idx = self.vertical_vocab.get(str(vertical_code), self.vertical_vocab.get("99", 0))
        asset_idx = self.asset_vocab.get(str(asset_name), self.asset_vocab.get("Unknown", 0))
        action_idx = self.action_vocab.get(primary_action.lower(), self.action_vocab.get("hacking", 1))

        # 1. Tokenize CVEs
        cve_tokens, extracted_cves, zero_days = self.tokenize_cves(cve_input)
        cve_count = len(extracted_cves)

        # 2. Environmental temporal features
        month_val = float(np.clip(month, 1, 12))
        month_sin = float(np.sin(2 * np.pi * month_val / 12.0))
        month_cos = float(np.cos(2 * np.pi * month_val / 12.0))
        cve_cnt_norm = float(np.clip(cve_count / 4.0, 0.0, 1.0))
        env_feats = torch.tensor([[month_sin, month_cos, cve_cnt_norm]], dtype=torch.float32)

        vert_tensor = torch.tensor([vert_idx], dtype=torch.long)
        asset_tensor = torch.tensor([asset_idx], dtype=torch.long)
        action_tensor = torch.tensor([action_idx], dtype=torch.long)

        # 3. Stage 1 Forward Pass
        logits_actor, logits_mitre, x1 = self.stage1_model(
            cve_tokens, vert_tensor, asset_tensor, action_tensor, env_feats
        )

        actor_probs = F.softmax(logits_actor, dim=-1).squeeze(0)  # [27]
        ttp_probs = torch.sigmoid(logits_mitre).squeeze(0)        # [21]

        # Extract top Stage 1 Actor
        top_actor_idx = int(actor_probs.argmax().item())
        top_actor_name = self.inv_actor_vocab.get(top_actor_idx, "<UNK_ACTOR>")
        top_actor_conf = float(actor_probs[top_actor_idx].item())

        # Top K Actors
        top_k_actor_indices = torch.topk(actor_probs, min(top_k, len(actor_probs))).indices.tolist()
        ranked_actors = [
            {
                "actor": self.inv_actor_vocab.get(idx, "<UNK_ACTOR>"),
                "probability": float(actor_probs[idx].item()),
                "is_apt": self.is_registry_apt(self.inv_actor_vocab.get(idx, "")),
            }
            for idx in top_k_actor_indices
        ]

        # Activated MITRE Techniques (confidence >= 30%)
        ttp_probs_np = ttp_probs.numpy()
        ranked_mitre_indices = np.argsort(ttp_probs_np)[::-1]
        active_ttps = [
            {
                "technique_id": self.inv_mitre_vocab[idx],
                "technique_name": self.valid_mitre_names.get(self.inv_mitre_vocab[idx], "Unknown Technique"),
                "probability": float(ttp_probs_np[idx]),
                "is_high_tier": self.inv_mitre_vocab[idx] in HIGH_TIER_TTPS,
            }
            for idx in ranked_mitre_indices
        ]

        # 4. Phase 4 Hybrid Routing Gate (Behavioral Extraction + GMM)
        raw_behav, scaled_behav = self.extract_behavioral_vector(
            cve_count=cve_count,
            action_count=num_actions,
            ttp_probs_np=ttp_probs_np,
            vertical_code=str(vertical_code),
            asset_name=str(asset_name),
            live_telemetry=live_telemetry,
        )

        gmm_posteriors = self.gmm.predict_proba(scaled_behav)[0]
        gmm_apt_prob = float(gmm_posteriors[self.apt_cluster_idx])

        # Routing decision logic
        weaponization_override = False
        if live_telemetry:
            cvss_val = float(live_telemetry.get("cvss_score", 0.0))
            is_net = str(live_telemetry.get("attack_vector", "")).upper() == "NETWORK"
            is_kev = bool(live_telemetry.get("is_cisa_kev", False))
            if is_kev or (cvss_val >= 9.0 and is_net):
                weaponization_override = True

        if self.is_registry_apt(top_actor_name) and top_actor_conf >= 0.50:
            assigned_route = "Route_A"
            routing_reason = "Primary_Registry_APT"
            route_badge = "High-Consequence Strategic APT (Known Registry)"
        elif gmm_apt_prob >= 0.65:
            assigned_route = "Route_A"
            if weaponization_override and not self.is_registry_apt(top_actor_name):
                routing_reason = "Secondary_GMM_Override_>=65% (Live_Weaponization_Elevated)"
                route_badge = "High-Consequence Strategic Threat (Live Machine-Speed Override >= 65%)"
            else:
                routing_reason = "Secondary_GMM_Override_>=65%"
                route_badge = "High-Consequence Strategic APT (GMM Behavioral Override >= 65%)"
        else:
            assigned_route = "Route_B"
            routing_reason = "Opportunistic_Surface_Route_B"
            route_badge = "Opportunistic Surface Attack (Broad Exposure Risk)"

        # 5. Construct Enriched X2 in R^88 = [X1 (40) || Actor_Probs (27) || TTP_Probs (21)]
        x2 = torch.cat([x1, actor_probs.unsqueeze(0), ttp_probs.unsqueeze(0)], dim=-1)  # [1, 88]

        # 6. Stage 2 Dual Horizon Forecast
        if assigned_route == "Route_A":
            s2_logits = self.route_a_engine(x2)
            s2_probs = F.softmax(s2_logits, dim=-1).squeeze(0)  # [21 assets]
            top_s2_indices = torch.topk(s2_probs, min(top_k, len(s2_probs))).indices.tolist()

            forecast_target_type = "Strategic Destination Asset (Route A)"
            forecast_results = [
                {
                    "target_code": self.inv_asset_vocab[idx],
                    "target_label": self.inv_asset_vocab[idx],
                    "probability": float(s2_probs[idx].item()),
                }
                for idx in top_s2_indices
            ]
        else:
            s2_logits = self.route_b_engine(x2)
            s2_probs = F.softmax(s2_logits, dim=-1).squeeze(0)  # [21 verticals]
            top_s2_indices = torch.topk(s2_probs, min(top_k, len(s2_probs))).indices.tolist()

            forecast_target_type = "Exposed Infrastructure Vertical (Route B)"
            forecast_results = [
                {
                    "target_code": self.inv_vertical_vocab[idx],
                    "target_label": NAICS_DESCRIPTIONS.get(
                        self.inv_vertical_vocab[idx], f"NAICS {self.inv_vertical_vocab[idx]}"
                    ),
                    "probability": float(s2_probs[idx].item()),
                }
                for idx in top_s2_indices
            ]

        # 7. Machine-Speed Containment Clock Assessment (Project KALADRISHTI v2)
        if live_telemetry:
            cvss = float(live_telemetry.get("cvss_score", 0.0))
            is_net = str(live_telemetry.get("attack_vector", "")).upper() == "NETWORK"
            is_kev = bool(live_telemetry.get("is_cisa_kev", False))

            if is_kev or (cvss >= 9.0 and is_net):
                containment_level = "CRITICAL"
                containment_window = "<10 Hours"
                containment_assessment = "CRITICAL: <10 Hours (Machine-Speed Active Exploitation)"
                containment_rationale = (
                    "Active exploitation in the wild (CISA KEV catalog) or critical network RCE vector "
                    "indicates automated or machine-speed threat planning. Requires immediate incident isolation."
                )
            elif cvss >= 7.5:
                containment_level = "HIGH"
                containment_window = "24–72 Hours"
                containment_assessment = "HIGH: 24–72 Hours (Rapid Weaponization Window)"
                containment_rationale = (
                    "High CVSS severity indicates elevated exploitability and rapid weaponization potential. "
                    "Patching or virtual patching required within 24–72 hours."
                )
            else:
                containment_level = "STANDARD"
                containment_window = "7–15 Days"
                containment_assessment = "STANDARD: 7–15 Days (Opportunistic Surface)"
                containment_rationale = (
                    "Opportunistic surface exposure without active automated weaponization. "
                    "Standard enterprise vulnerability management patching cycle applies."
                )

            containment_horizon = {
                "assessment": containment_assessment,
                "level": containment_level,
                "window": containment_window,
                "rationale": containment_rationale,
            }
            behavioral_fingerprint = {
                "telemetry_source": "Live CISA KEV + NIST NVD 2.0 API" if not live_telemetry.get("is_offline_fallback") else "Curated Offline Threat Profile",
                "cvss_score": live_telemetry.get("cvss_score"),
                "cvss_severity": live_telemetry.get("cvss_severity"),
                "attack_vector": live_telemetry.get("attack_vector"),
                "is_cisa_kev": is_kev,
                "kev_ransomware_use": live_telemetry.get("kev_ransomware_use", "None"),
                "cwe_ids": live_telemetry.get("cwe_ids", []),
                "mitre_hints": live_telemetry.get("mitre_hints", []),
                "containment_assessment": containment_assessment,
                "weaponization_override_applied": (
                    weaponization_override
                    and assigned_route == "Route_A"
                    and any(term in routing_reason for term in ["Elevated", "Override"])
                ),
            }
        else:
            containment_horizon = {
                "assessment": "STANDARD: 7–15 Days (Opportunistic Surface)",
                "level": "STANDARD",
                "window": "7–15 Days",
                "rationale": "Static baseline incident evaluation without live CVSS/KEV feed integration.",
            }
            behavioral_fingerprint = {
                "telemetry_source": "Static Baseline (No Live Telemetry)",
                "cvss_score": None,
                "cvss_severity": None,
                "attack_vector": None,
                "is_cisa_kev": False,
                "kev_ransomware_use": "None",
                "cwe_ids": [],
                "mitre_hints": [],
                "containment_assessment": "STANDARD: 7–15 Days (Opportunistic Surface)",
                "weaponization_override_applied": False,
            }

        return {
            "inputs": {
                "cves_detected": extracted_cves,
                "zero_days_detected": zero_days,
                "vertical_code": str(vertical_code),
                "vertical_label": NAICS_DESCRIPTIONS.get(str(vertical_code), f"NAICS {vertical_code}"),
                "asset_name": str(asset_name),
                "action_name": str(action_name),
                "month": month,
                "live_telemetry_provided": bool(live_telemetry),
            },
            "stage1": {
                "predicted_actor": top_actor_name,
                "actor_confidence": top_actor_conf,
                "is_registry_apt": self.is_registry_apt(top_actor_name),
                "ranked_actors": ranked_actors,
                "active_ttps": active_ttps,
                "x1_shape": list(x1.shape),
                "x1_norm": float(torch.norm(x1).item()),
            },
            "gmm_routing": {
                "assigned_route": assigned_route,
                "routing_reason": routing_reason,
                "route_badge": route_badge,
                "gmm_apt_prob": gmm_apt_prob,
                "operational_velocity": float(raw_behav[0, 0]),
                "ttp_difficulty_tier": float(raw_behav[0, 1]),
                "commercial_valuation": float(raw_behav[0, 2]),
                "scaled_vector": scaled_behav[0].tolist(),
                "weaponization_override": weaponization_override,
            },
            "stage2": {
                "x2_shape": list(x2.shape),
                "forecast_target_type": forecast_target_type,
                "top_forecasts": forecast_results,
            },
            "containment_horizon": containment_horizon,
            "behavioral_fingerprint": behavioral_fingerprint,
        }

    def get_benchmarks(self) -> Dict[str, pd.DataFrame]:
        """Return historical 2026 forecast and teacher-forcing benchmark tables."""
        return {
            "df_2026_forecast": self.df_2026_forecast.copy(),
            "train_s1_errors": self.train_s1_errors.copy(),
            "test_s1_errors": self.test_s1_errors.copy(),
        }


# Global pipeline instance cache
_GLOBAL_PIPELINE: Optional[KaladrishtiPipeline] = None


def load_kaladrishti_pipeline(artifacts_dir: str = "artifacts") -> KaladrishtiPipeline:
    """Singleton loader for KaladrishtiPipeline."""
    global _GLOBAL_PIPELINE
    if _GLOBAL_PIPELINE is None:
        _GLOBAL_PIPELINE = KaladrishtiPipeline(artifacts_dir=artifacts_dir)
    return _GLOBAL_PIPELINE


def predict_threat_horizon(
    cve_input: Union[str, List[str]],
    vertical_code: str,
    asset_name: str,
    action_name: Union[str, List[str]],
    action_count: Optional[int] = None,
    month: int = 1,
    top_k: int = 5,
    live_telemetry: Optional[Dict[str, Any]] = None,
    artifacts_dir: str = "artifacts",
) -> Dict[str, Any]:
    """Top-level convenience prediction function."""
    pipeline = load_kaladrishti_pipeline(artifacts_dir=artifacts_dir)
    return pipeline.predict(
        cve_input=cve_input,
        vertical_code=vertical_code,
        asset_name=asset_name,
        action_name=action_name,
        action_count=action_count,
        month=month,
        top_k=top_k,
        live_telemetry=live_telemetry,
    )


# Backward-compatibility alias
predict_horizon = predict_threat_horizon


def get_validation_benchmarks(artifacts_dir: str = "artifacts") -> Dict[str, pd.DataFrame]:
    """Retrieve historical 2026 forecast and stage 1 teacher-forcing logs."""
    pipeline = load_kaladrishti_pipeline(artifacts_dir=artifacts_dir)
    return pipeline.get_benchmarks()
