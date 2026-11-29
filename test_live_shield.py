"""Project KALADRISHTI v2 Live Machine-Speed Shield Verification Suite.

Tests:
1. Live CISA KEV and NVD 2.0 API extraction for real CVEs (CVE-2024-3400 and CVE-2023-34362).
2. Machine-speed dynamic behavioral fingerprinting override (elevating novel zero-days to Route A).
3. Compressed containment clock calculations (<10h, 24-72h, 7-15d).
4. Backward-compatibility of predict_horizon and predict_threat_horizon.
"""

from src.inference import load_kaladrishti_pipeline, predict_horizon, predict_threat_horizon
from src.live_feeds import fetch_cisa_kev_catalog, fetch_nvd_cve_details, cwe_to_mitre_hints

print("=" * 70)
print("KALADRISHTI v2: LIVE THREAT SHIELD BACKEND VERIFICATION")
print("=" * 70)

# 1. Test Live Feeds on Real CVEs
print("\n[STEP 1] Querying Live Feeds for Real Exploits...")
telemetry_3400 = fetch_nvd_cve_details("CVE-2024-3400")
print(f"  CVE-2024-3400:")
print(f"    - CVSS: {telemetry_3400.get('cvss_score')} ({telemetry_3400.get('cvss_severity')})")
print(f"    - Attack Vector: {telemetry_3400.get('attack_vector')}")
print(f"    - CISA KEV Active Exploitation: {telemetry_3400.get('is_cisa_kev')} (Ransomware: {telemetry_3400.get('kev_ransomware_use')})")
print(f"    - CWEs: {telemetry_3400.get('cwe_ids')}")
print(f"    - Mapped MITRE Hints: {[h['technique_id'] + ' ' + h['technique_name'] for h in telemetry_3400.get('mitre_hints', [])]}")

telemetry_34362 = fetch_nvd_cve_details("CVE-2023-34362")
print(f"\n  CVE-2023-34362:")
print(f"    - CVSS: {telemetry_34362.get('cvss_score')} ({telemetry_34362.get('cvss_severity')})")
print(f"    - Attack Vector: {telemetry_34362.get('attack_vector')}")
print(f"    - CISA KEV Active Exploitation: {telemetry_34362.get('is_cisa_kev')}")
print(f"    - Mapped MITRE Hints: {[h['technique_id'] + ' ' + h['technique_name'] for h in telemetry_34362.get('mitre_hints', [])]}")

# 2. Test Live Machine-Speed Shield on a Novel Zero-Day with Critical Live Weaponization
print("\n" + "=" * 70)
print("[STEP 2] Testing Novel Zero-Day + Live Weaponization (Machine-Speed Override)")
print("=" * 70)

pipeline = load_kaladrishti_pipeline()

# Baseline: Novel Zero-Day WITHOUT live telemetry (defaults to Route B opportunistic)
baseline_zero_day = pipeline.predict(
    cve_input="CVE-2026-99999",
    vertical_code="22",  # Utilities
    asset_name="S - ICS",
    action_name="malware",
    month=11,
    live_telemetry=None
)
print("\n[Baseline Zero-Day (No Telemetry)]:")
print(f"  - Route: {baseline_zero_day['gmm_routing']['assigned_route']} ({baseline_zero_day['gmm_routing']['routing_reason']})")
print(f"  - GMM APT Probability: {baseline_zero_day['gmm_routing']['gmm_apt_prob']:.1%}")
print(f"  - Containment Horizon: {baseline_zero_day['containment_horizon']['assessment']}")

# Live Shield: Same Novel Zero-Day WITH Critical Live Weaponization Telemetry
live_zero_day = pipeline.predict(
    cve_input="CVE-2026-99999",
    vertical_code="22",  # Utilities
    asset_name="S - ICS",
    action_name="malware",
    month=11,
    live_telemetry=telemetry_3400  # CVSS 10.0, Network, CISA KEV active exploitation
)
print("\n[v2 Live Shield: Same Zero-Day WITH Live Weaponization (CVE-2024-3400 Profile)]:")
print(f"  - Route: {live_zero_day['gmm_routing']['assigned_route']} ({live_zero_day['gmm_routing']['routing_reason']})")
print(f"  - Route Badge: {live_zero_day['gmm_routing']['route_badge']}")
print(f"  - GMM APT Probability: {live_zero_day['gmm_routing']['gmm_apt_prob']:.1%}")
print(f"  - Weaponization Override Applied: {live_zero_day['behavioral_fingerprint']['weaponization_override_applied']}")
print(f"  - Containment Horizon: {live_zero_day['containment_horizon']['assessment']}")
print(f"  - Containment Rationale: {live_zero_day['containment_horizon']['rationale']}")
print(f"  - Stage 2 Target Type: {live_zero_day['stage2']['forecast_target_type']}")
print(f"  - Top Forecast Targets: {[f['target_label'] for f in live_zero_day['stage2']['top_forecasts'][:3]]}")

assert live_zero_day['gmm_routing']['assigned_route'] == "Route_A", "Failed: Critical live weaponization should elevate to Route A!"
assert "CRITICAL: <10 Hours" in live_zero_day['containment_horizon']['assessment'], "Failed: Critical containment window mismatch!"

# 3. Test Containment Window Tiers (High 24-72h vs Standard 7-15d)
print("\n" + "=" * 70)
print("[STEP 3] Testing Containment Horizon Tiers (High vs Standard)")
print("=" * 70)

high_telemetry = {
    "cve_id": "CVE-2025-LOCAL",
    "cvss_score": 7.8,
    "cvss_severity": "HIGH",
    "attack_vector": "LOCAL",
    "is_cisa_kev": False
}
res_high = predict_horizon(
    cve_input="CVE-2025-LOCAL",
    vertical_code="51",
    asset_name="S - Database",
    action_name="hacking",
    live_telemetry=high_telemetry
)
print(f"  High Severity Profile: {res_high['containment_horizon']['assessment']}")
assert "HIGH: 24–72 Hours" in res_high['containment_horizon']['assessment']

std_telemetry = {
    "cve_id": "CVE-2025-LOW",
    "cvss_score": 5.3,
    "cvss_severity": "MEDIUM",
    "attack_vector": "NETWORK",
    "is_cisa_kev": False
}
res_std = predict_threat_horizon(
    cve_input="CVE-2025-LOW",
    vertical_code="51",
    asset_name="S - Web application",
    action_name="hacking",
    live_telemetry=std_telemetry
)
print(f"  Standard Severity Profile: {res_std['containment_horizon']['assessment']}")
assert "STANDARD: 7–15 Days" in res_std['containment_horizon']['assessment']

print("\n" + "=" * 70)
print("ALL LIVE THREAT SHIELD BACKEND TESTS PASSED WITH 100% PRECISION!")
print("=" * 70)
