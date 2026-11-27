import sys
from src.inference import load_kaladrishti_pipeline, get_validation_benchmarks

print("Loading pipeline...")
pipeline = load_kaladrishti_pipeline()
print("Pipeline loaded successfully!")

# Test 1: Known multi-CVE MOVEit Transfer campaign
print("\n" + "=" * 60)
print("TEST 1: Known Multi-CVE Campaign (MOVEit Transfer CVE-2023-34362, CVE-2023-35036)")
res1 = pipeline.predict(
    cve_input=["CVE-2023-34362", "CVE-2023-35036"],
    vertical_code="52",  # Finance
    asset_name="S - Web application",
    action_name="hacking",
    month=6,
)
print("Inputs detected:", res1["inputs"])
print(
    f"Stage 1 Predicted Actor: {res1['stage1']['predicted_actor']} ({res1['stage1']['actor_confidence']:.2%})"
)
print("Stage 1 Top Active TTPs:")
for t in res1["stage1"]["active_ttps"][:3]:
    print(f"  - {t['technique_id']} ({t['technique_name']}): {t['probability']:.2%}")
print(f"Stage 1 X1 Shape: {res1['stage1']['x1_shape']}")
print(
    f"GMM Routing Decision: {res1['gmm_routing']['assigned_route']} "
    f"(Reason: {res1['gmm_routing']['routing_reason']}, APT Prob: {res1['gmm_routing']['gmm_apt_prob']:.2%})"
)
print(f"Stage 2 X2 Shape: {res1['stage2']['x2_shape']}")
print(f"Stage 2 Target Type: {res1['stage2']['forecast_target_type']}")
print("Stage 2 Forecasts:")
for f in res1["stage2"]["top_forecasts"][:3]:
    print(f"  - {f['target_code']} ({f['target_label']}): {f['probability']:.2%}")

# Test 2: Unseen Zero-Day CVE
print("\n" + "=" * 60)
print("TEST 2: Unseen Zero-Day Campaign (CVE-2026-99999)")
res2 = pipeline.predict(
    cve_input=["CVE-2026-99999"],
    vertical_code="22",  # Utilities / Energy
    asset_name="S - ICS",
    action_name="malware",
    month=11,
)
print("Inputs detected:", res2["inputs"])
print("Zero-Days Detected:", res2["inputs"]["zero_days_detected"])
print(
    f"Stage 1 Predicted Actor: {res2['stage1']['predicted_actor']} ({res2['stage1']['actor_confidence']:.2%})"
)
print("Stage 1 Top Active TTPs:")
for t in res2["stage1"]["active_ttps"][:3]:
    print(f"  - {t['technique_id']} ({t['technique_name']}): {t['probability']:.2%}")
print(
    f"GMM Routing Decision: {res2['gmm_routing']['assigned_route']} "
    f"(Reason: {res2['gmm_routing']['routing_reason']}, APT Prob: {res2['gmm_routing']['gmm_apt_prob']:.2%})"
)
print(f"Stage 2 Target Type: {res2['stage2']['forecast_target_type']}")
print("Stage 2 Forecasts:")
for f in res2["stage2"]["top_forecasts"][:3]:
    print(f"  - {f['target_code']} ({f['target_label']}): {f['probability']:.2%}")

# Test 3: Strategic Route A APT Trigger via GMM Behavioral Override (>= 65% Floor)
print("\n" + "=" * 60)
print("TEST 3: High-Sophistication Strategic Campaign (Multi-CVE & High-Value Asset in Finance)")
res3 = pipeline.predict(
    cve_input=["CVE-2023-34362", "CVE-2023-35036", "CVE-2023-35708"],
    vertical_code="52",  # Finance & Banking
    asset_name="S - Database",
    action_name=["hacking", "malware", "misuse"],
    action_count=5,
    month=6,
)
print("Inputs detected:", res3["inputs"])
print(
    f"Stage 1 Predicted Actor: {res3['stage1']['predicted_actor']} ({res3['stage1']['actor_confidence']:.2%})"
)
print(
    f"GMM Routing Decision: {res3['gmm_routing']['assigned_route']} "
    f"(Reason: {res3['gmm_routing']['routing_reason']}, APT Prob: {res3['gmm_routing']['gmm_apt_prob']:.2%})"
)
print(f"Stage 2 Target Type: {res3['stage2']['forecast_target_type']}")
print("Stage 2 Forecasts:")
for f in res3["stage2"]["top_forecasts"][:3]:
    print(f"  - {f['target_code']} ({f['target_label']}): {f['probability']:.2%}")

# Test 4: Validation Benchmarks
print("\n" + "=" * 60)
print("TEST 4: Validation Benchmarks Data Retrieval")
benchmarks = get_validation_benchmarks()
print("df_2026_forecast shape:", benchmarks["df_2026_forecast"].shape)
print("train_s1_errors shape:", benchmarks["train_s1_errors"].shape)
print("All Smoke Tests Passed Successfully!")
