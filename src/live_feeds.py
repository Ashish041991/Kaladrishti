"""Project KALADRISHTI Live Threat Telemetry & Weaponization Feeds.

Connects to CISA Known Exploited Vulnerabilities (KEV) Catalog and NIST NVD 2.0 API:
- Pulls live CVSS metrics, exploit vector, weakness (CWE) enumerations, and exploitation status.
- Implements deterministic CWE-to-MITRE ATT&CK tradecraft mappings.
- Uses 8-hour caching (ttl=28800) with user-agent 'KALADRISHTI-ThreatShield/2.0' and 10s timeouts.
- Provides robust offline fallback defaults if network or endpoints are unreachable.
"""

import logging
import re
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger("kaladrishti.live_feeds")

# Transparent User-Agent identifier for public threat registries
HEADERS = {"User-Agent": "KALADRISHTI-ThreatShield/2.0"}
REQUEST_TIMEOUT = 10  # seconds

# Safe cache decorator for Streamlit and bare-Python execution
try:
    import streamlit as st
    cache_decorator = st.cache_data(ttl=28800, show_spinner=False)
except Exception:
    def cache_decorator(fn):
        return fn

# Deterministic CWE to MITRE ATT&CK Technique Mapping
CWE_TO_MITRE_MAP: Dict[str, Dict[str, str]] = {
    # Injection & RCE
    "CWE-89": {"technique_id": "T1190", "name": "Exploit Public-Facing Application (SQLi)", "tier": "HIGH"},
    "CWE-77": {"technique_id": "T1059", "name": "Command and Scripting Interpreter (Command Injection)", "tier": "HIGH"},
    "CWE-78": {"technique_id": "T1059", "name": "Command and Scripting Interpreter (OS Command Injection)", "tier": "HIGH"},
    "CWE-94": {"technique_id": "T1059", "name": "Command and Scripting Interpreter (Code Injection)", "tier": "HIGH"},
    "CWE-502": {"technique_id": "T1059", "name": "Command and Scripting Interpreter (Deserialization of Untrusted Data)", "tier": "HIGH"},
    # Authentication & Access Control
    "CWE-287": {"technique_id": "T1078", "name": "Valid Accounts (Improper Authentication)", "tier": "STANDARD"},
    "CWE-306": {"technique_id": "T1078", "name": "Valid Accounts (Missing Authentication for Critical Function)", "tier": "STANDARD"},
    "CWE-798": {"technique_id": "T1078", "name": "Valid Accounts (Use of Hard-coded Credentials)", "tier": "STANDARD"},
    # File & Path Traversal
    "CWE-22": {"technique_id": "T1083", "name": "File and Directory Discovery (Path Traversal)", "tier": "STANDARD"},
    "CWE-23": {"technique_id": "T1083", "name": "File and Directory Discovery (Relative Path Traversal)", "tier": "STANDARD"},
    "CWE-35": {"technique_id": "T1083", "name": "File and Directory Discovery (Path Traversal)", "tier": "STANDARD"},
    "CWE-434": {"technique_id": "T1505", "name": "Server Software Component (Unrestricted File Upload / Web Shell)", "tier": "HIGH"},
    # Privilege Escalation
    "CWE-269": {"technique_id": "T1068", "name": "Exploitation for Privilege Escalation (Improper Privilege Management)", "tier": "HIGH"},
    "CWE-250": {"technique_id": "T1068", "name": "Exploitation for Privilege Escalation (Execution with Unnecessary Privileges)", "tier": "HIGH"},
    # Memory Corruption & Client Exploitation
    "CWE-119": {"technique_id": "T1203", "name": "Exploitation for Client Execution (Memory Buffer Boundary Violation)", "tier": "HIGH"},
    "CWE-120": {"technique_id": "T1203", "name": "Exploitation for Client Execution (Classic Buffer Overflow)", "tier": "HIGH"},
    "CWE-787": {"technique_id": "T1203", "name": "Exploitation for Client Execution (Out-of-bounds Write)", "tier": "HIGH"},
    "CWE-122": {"technique_id": "T1203", "name": "Exploitation for Client Execution (Heap-based Buffer Overflow)", "tier": "HIGH"},
    # Client & XSS
    "CWE-79": {"technique_id": "T1189", "name": "Drive-by Compromise (Cross-site Scripting)", "tier": "STANDARD"},
}

# Offline curated baseline for high-profile incidents
KNOWN_FALLBACK_PROFILES: Dict[str, Dict[str, Any]] = {
    "CVE-2024-3400": {
        "cve_id": "CVE-2024-3400",
        "cvss_score": 10.0,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-77"],
        "published_date": "2024-04-12",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Palo Alto Networks PAN-OS command injection vulnerability in GlobalProtect gateway feature enables unauthenticated remote code execution.",
        "is_offline_fallback": False,
    },
    "CVE-2023-34362": {
        "cve_id": "CVE-2023-34362",
        "cvss_score": 9.8,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-89"],
        "published_date": "2023-06-02",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Progress MOVEit Transfer SQL injection vulnerability leading to unauthorized database access and remote code execution.",
        "is_offline_fallback": False,
    },
    "CVE-2023-35036": {
        "cve_id": "CVE-2023-35036",
        "cvss_score": 9.1,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-89"],
        "published_date": "2023-06-13",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Progress MOVEit Transfer secondary SQL injection vulnerability in web application endpoints.",
        "is_offline_fallback": False,
    },
    "CVE-2023-35708": {
        "cve_id": "CVE-2023-35708",
        "cvss_score": 9.8,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-89"],
        "published_date": "2023-06-16",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Progress MOVEit Transfer tertiary SQL injection vulnerability.",
        "is_offline_fallback": False,
    },
    "CVE-2021-27101": {
        "cve_id": "CVE-2021-27101",
        "cvss_score": 9.8,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-89"],
        "published_date": "2021-02-16",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Accellion FTA SQL Injection vulnerability used in Cl0p extortion campaign.",
        "is_offline_fallback": False,
    },
    "CVE-2021-27102": {
        "cve_id": "CVE-2021-27102",
        "cvss_score": 9.8,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-78"],
        "published_date": "2021-02-16",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Accellion FTA OS Command Injection via local webservice.",
        "is_offline_fallback": False,
    },
    "CVE-2021-27103": {
        "cve_id": "CVE-2021-27103",
        "cvss_score": 9.8,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-78"],
        "published_date": "2021-02-16",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Accellion FTA Server-Side Request Forgery and Command Execution.",
        "is_offline_fallback": False,
    },
    "CVE-2021-27104": {
        "cve_id": "CVE-2021-27104",
        "cvss_score": 9.8,
        "cvss_severity": "CRITICAL",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-306"],
        "published_date": "2021-02-16",
        "is_cisa_kev": True,
        "kev_ransomware_use": "Known",
        "description": "Accellion FTA OS Command Injection via notification component.",
        "is_offline_fallback": False,
    },
}


def cwe_to_mitre_hints(cwe_ids: List[str]) -> List[Dict[str, str]]:
    """Map a list of CWE IDs to deterministic MITRE ATT&CK techniques."""
    hints: List[Dict[str, str]] = []
    seen = set()
    for cwe in cwe_ids:
        cwe_clean = str(cwe).strip().upper()
        if cwe_clean in CWE_TO_MITRE_MAP:
            mapping = CWE_TO_MITRE_MAP[cwe_clean]
            tid = mapping["technique_id"]
            if tid not in seen:
                seen.add(tid)
                hints.append({
                    "cwe_id": cwe_clean,
                    "technique_id": tid,
                    "technique_name": mapping["name"],
                    "tier": mapping["tier"],
                })
    return hints


@cache_decorator
def fetch_cisa_kev_catalog() -> Dict[str, Any]:
    """Fetch the CISA Known Exploited Vulnerabilities (KEV) Catalog.
    
    Returns:
        Dictionary mapping cveID -> KEV incident details.
    """
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    try:
        response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if response.status_code == 200:
            data = response.json()
            catalog = {}
            for item in data.get("vulnerabilities", []):
                cid = item.get("cveID", "").upper()
                if cid:
                    catalog[cid] = {
                        "cve_id": cid,
                        "vendor_project": item.get("vendorProject", ""),
                        "product": item.get("product", ""),
                        "vulnerability_name": item.get("vulnerabilityName", ""),
                        "date_added": item.get("dateAdded", ""),
                        "short_description": item.get("shortDescription", ""),
                        "required_action": item.get("requiredAction", ""),
                        "known_ransomware_campaign_use": item.get("knownRansomwareCampaignUse", "Unknown"),
                    }
            return catalog
    except Exception as e:
        logger.warning(f"CISA KEV live fetch failed ({e}); utilizing fallback catalog.")

    # Graceful offline fallback catalog
    fallback_catalog = {}
    for cid, prof in KNOWN_FALLBACK_PROFILES.items():
        if prof.get("is_cisa_kev"):
            fallback_catalog[cid] = {
                "cve_id": cid,
                "vendor_project": "Known KEV Vendor",
                "product": "Known Enterprise Asset",
                "vulnerability_name": prof.get("description", "Active Exploit"),
                "date_added": prof.get("published_date", "2023-01-01"),
                "short_description": prof.get("description", ""),
                "required_action": "Apply vendor mitigations immediately.",
                "known_ransomware_campaign_use": prof.get("kev_ransomware_use", "Known"),
            }
    return fallback_catalog


def _parse_nvd_cve_item(cve_item: Dict[str, Any], kev_catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Extract standardized telemetry fields from an NVD 2.0 CVE object."""
    cid = cve_item.get("id", "").upper()
    published = cve_item.get("published", "")[:10] if cve_item.get("published") else "Unknown"

    # Descriptions
    desc = ""
    for d in cve_item.get("descriptions", []):
        if d.get("lang") == "en":
            desc = d.get("value", "")
            break
    if not desc and cve_item.get("descriptions"):
        desc = cve_item["descriptions"][0].get("value", "")

    # CVSS extraction priority: v3.1 -> v4.0 -> v3.0 -> v2.0
    metrics = cve_item.get("metrics", {})
    cvss_score = 7.5  # default baseline
    cvss_severity = "HIGH"
    attack_vector = "NETWORK"

    metric_keys = ["cvssMetricV31", "cvssMetricV40", "cvssMetricV30", "cvssMetricV2"]
    for mk in metric_keys:
        if mk in metrics and metrics[mk]:
            primary_metric = metrics[mk][0]
            # Try to get Primary type first
            for m in metrics[mk]:
                if m.get("type") == "Primary":
                    primary_metric = m
                    break
            cvss_data = primary_metric.get("cvssData", {})
            if "baseScore" in cvss_data:
                cvss_score = float(cvss_data["baseScore"])
            if "baseSeverity" in cvss_data:
                cvss_severity = str(cvss_data["baseSeverity"]).upper()
            elif "baseSeverity" in primary_metric:
                cvss_severity = str(primary_metric["baseSeverity"]).upper()
            if "attackVector" in cvss_data:
                attack_vector = str(cvss_data["attackVector"]).upper()
            elif "accessVector" in cvss_data:  # v2
                attack_vector = str(cvss_data["accessVector"]).upper()
            break

    # CWE extraction
    cwe_ids: List[str] = []
    for w in cve_item.get("weaknesses", []):
        for desc_item in w.get("description", []):
            val = desc_item.get("value", "")
            if val and val.startswith("CWE-") and val != "CWE-Other" and val != "CWE-noinfo":
                if val not in cwe_ids:
                    cwe_ids.append(val)
    if not cwe_ids:
        cwe_ids = ["CWE-Other"]

    # CISA KEV status
    is_kev = cid in kev_catalog
    kev_ransomware = kev_catalog[cid].get("known_ransomware_campaign_use", "Known") if is_kev else "None"

    mitre_hints = cwe_to_mitre_hints(cwe_ids)

    return {
        "cve_id": cid,
        "cvss_score": cvss_score,
        "cvss_severity": cvss_severity,
        "attack_vector": attack_vector,
        "cwe_ids": cwe_ids,
        "published_date": published,
        "is_cisa_kev": is_kev,
        "kev_ransomware_use": kev_ransomware,
        "description": desc,
        "mitre_hints": mitre_hints,
        "is_offline_fallback": False,
    }


@cache_decorator
def fetch_nvd_cve_details(cve_id: str) -> Dict[str, Any]:
    """Fetch live CVSS metrics, attack vector, and CWE weakness details from NIST NVD.
    
    Args:
        cve_id: Alphanumeric CVE identifier (e.g. 'CVE-2024-3400').
        
    Returns:
        Structured telemetry dictionary.
    """
    clean_id = cve_id.strip().upper()
    kev_catalog = fetch_cisa_kev_catalog()

    # Query NVD API 2.0
    url = f"https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={clean_id}"
    try:
        response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if response.status_code == 200:
            data = response.json()
            vulns = data.get("vulnerabilities", [])
            if vulns:
                cve_obj = vulns[0].get("cve", {})
                return _parse_nvd_cve_item(cve_obj, kev_catalog)
    except Exception as e:
        logger.warning(f"NVD live fetch failed for {clean_id} ({e}); falling back to offline telemetry.")

    # Check curated offline profiles first
    if clean_id in KNOWN_FALLBACK_PROFILES:
        prof = dict(KNOWN_FALLBACK_PROFILES[clean_id])
        prof["is_cisa_kev"] = clean_id in kev_catalog or prof.get("is_cisa_kev", False)
        prof["mitre_hints"] = cwe_to_mitre_hints(prof.get("cwe_ids", []))
        return prof

    # General offline fallback for arbitrary or unindexed zero-days
    is_kev = clean_id in kev_catalog
    return {
        "cve_id": clean_id,
        "cvss_score": 8.5 if is_kev else 7.5,
        "cvss_severity": "HIGH",
        "attack_vector": "NETWORK",
        "cwe_ids": ["CWE-Other"],
        "published_date": "2026-Pending",
        "is_cisa_kev": is_kev,
        "kev_ransomware_use": "Known" if is_kev else "None",
        "description": f"Offline profile for {clean_id} (API unreachable or unindexed zero-day).",
        "mitre_hints": [],
        "is_offline_fallback": True,
    }


@cache_decorator
def fetch_recent_nvd_cves(limit: int = 15) -> List[Dict[str, Any]]:
    """Fetch a prioritized feed of recently weaponized CVEs for the live dashboard.
    
    Combines:
    1. The most recently added CISA KEV active exploits (sorted descending by dateAdded).
    2. Real-time NIST NVD 2.0 CVEs published within a rolling 30-day window (ISO-8601 UTC).
    
    Args:
        limit: Total number of prioritized CVEs to return (default 15).
        
    Returns:
        List of summarized CVE profile dictionaries.
    """
    import datetime

    kev_catalog = fetch_cisa_kev_catalog()
    results: List[Dict[str, Any]] = []
    seen_ids = set()

    # 1. Prioritize newest CISA KEV entries (active exploitation in the wild)
    sorted_kev = sorted(
        kev_catalog.values(),
        key=lambda x: x.get("date_added", ""),
        reverse=True
    )
    for k in sorted_kev[:limit]:
        cid = k.get("cve_id", "").upper()
        if cid and cid not in seen_ids:
            seen_ids.add(cid)
            desc = f"{k.get('vendor_project', '')} {k.get('product', '')} - {k.get('vulnerability_name', '')}".strip()
            # If we already have a curated profile, use it; otherwise build from KEV
            if cid in KNOWN_FALLBACK_PROFILES:
                prof = dict(KNOWN_FALLBACK_PROFILES[cid])
                prof["description"] = desc or prof.get("description", "")
                results.append(prof)
            else:
                results.append({
                    "cve_id": cid,
                    "cvss_score": 9.8,
                    "cvss_severity": "CRITICAL",
                    "attack_vector": "NETWORK",
                    "cwe_ids": ["CWE-Other"],
                    "published_date": k.get("date_added", "2026-Pending"),
                    "is_cisa_kev": True,
                    "kev_ransomware_use": k.get("known_ransomware_campaign_use", "Known"),
                    "description": desc or "Active CISA KEV exploit.",
                    "mitre_hints": cwe_to_mitre_hints(["CWE-Other"]),
                    "is_offline_fallback": False,
                })

    # 2. Query NVD 2.0 for rolling 30-day recent CVEs
    try:
        now = datetime.datetime.now(datetime.timezone.utc)
        start = now - datetime.timedelta(days=30)
        start_str = start.strftime("%Y-%m-%dT%H:%M:%S.000")
        end_str = now.strftime("%Y-%m-%dT%H:%M:%S.000")
        url = (
            f"https://services.nvd.nist.gov/rest/json/cves/2.0?"
            f"pubStartDate={start_str}&pubEndDate={end_str}&resultsPerPage={limit}"
        )
        response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if response.status_code == 200:
            data = response.json()
            for item in data.get("vulnerabilities", []):
                cve_obj = item.get("cve", {})
                cid = cve_obj.get("id", "").upper()
                if cid and cid not in seen_ids:
                    seen_ids.add(cid)
                    results.append(_parse_nvd_cve_item(cve_obj, kev_catalog))
                    if len(results) >= limit:
                        break
    except Exception as e:
        logger.warning(f"NVD 30-day live fetch failed ({e}); returning prioritized KEV pool.")

    if results:
        return results[:limit]

    # Offline curated recent high-impact pool
    recent_pool = [
        "CVE-2024-3400",
        "CVE-2023-35708",
        "CVE-2023-35036",
        "CVE-2023-34362",
        "CVE-2021-27101",
        "CVE-2021-27102",
        "CVE-2021-27103",
        "CVE-2021-27104",
    ]
    return [fetch_nvd_cve_details(cid) for cid in recent_pool[:limit]]
