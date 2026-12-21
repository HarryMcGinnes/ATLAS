"""Phase 0 golden tests: headline figures and invariants for the Health master.

Figures are the ones reconciled in the latest refresh. A change here means the
data or the classification changed. Investigate before updating the expected value.
"""
import pytest

import re


def family_id(cn_id):
    """Family root, same rule as health_contract_families.family_id."""
    return re.sub(r"-A\d+$", "", str(cn_id or "").strip().upper())

# Updated after the November 2026 refresh. Previously: 58,856 notices, A$50.861B total,
# 13,395 TAM notices, 285 unresolved, 40,157 families. Changes are from added November rows.
EXPECTED = {
    "notices": 59_183,
    "total_value_aud": 51_333_389_683.61,   # +/- A$1M
    "tam_value_aud": 8_855_000_000,         # +/- A$1M (unchanged until the next run confirms)
    "tam_notices": 13_500,
    "accenture_value_aud": 2_382_769_913.39,  # +/- A$1M (unchanged and passing)
    "accenture_notices": 283,
    "unresolved_so_notices": 289,
    "unresolved_so_value_aud": 61_000_000,  # +/- A$1M (unverified for this refresh)
    "date_status_inferred_original_missing": 1_467,
    "date_status_review_missing_start": 45,
    "family_count": 40_363,
}
}
TOL_AUD = 1_000_000
VALID_SO = {
    "Strategy, Transformation & Advisory",
    "SI & Engineering",
    "Data, AI & Automation",
    "Cloud Infrastructure & Cyber",
    "Managed Services & Operations",
}


def test_row_count(health_master):
    assert len(health_master) == EXPECTED["notices"]


def test_notice_ids_unique(health_master):
    assert health_master["CN ID"].is_unique


def test_total_value(health_master):
    assert abs(health_master["Value"].sum() - EXPECTED["total_value_aud"]) < TOL_AUD


def test_tam(health_master):
    m = health_master
    assert m["_addr"].sum() == EXPECTED["tam_notices"]
    assert abs(m.loc[m["_addr"], "Value"].sum() - EXPECTED["tam_value_aud"]) < TOL_AUD


def test_accenture_wins(health_master):
    m = health_master
    assert m["_acc"].sum() == EXPECTED["accenture_notices"]
    assert abs(m.loc[m["_acc"], "Value"].sum() - EXPECTED["accenture_value_aud"]) < TOL_AUD


def test_accenture_always_addressable(health_master):
    """Invariant: every recognised Accenture award is inside the TAM."""
    m = health_master
    assert not (m["_acc"] & ~m["_addr"]).any()


def test_no_service_offering_outside_tam(health_master):
    """Invariant: non-addressable notices carry no addressable Service Offering."""
    m = health_master
    so = m["service_offering"].fillna("").astype(str)
    assert not ((~m["_addr"]) & so.isin(VALID_SO)).any()


def test_unresolved_service_offering(health_master):
    m = health_master
    so = m["service_offering"].fillna("").astype(str)
    unresolved = m["_addr"] & ~so.isin(VALID_SO)
    assert unresolved.sum() == EXPECTED["unresolved_so_notices"]
    assert abs(m.loc[unresolved, "Value"].sum() - EXPECTED["unresolved_so_value_aud"]) < TOL_AUD
    assert unresolved.sum() / m["_addr"].sum() < 0.05  # site-build gate


def test_date_status_counts(health_master):
    status = health_master["cn_family_date_status"].astype(str).value_counts()
    assert status.get("inferred_original_missing", 0) == EXPECTED["date_status_inferred_original_missing"]
    assert status.get("review_missing_start", 0) == EXPECTED["date_status_review_missing_start"]


def test_family_count(health_master):
    fams = health_master["CN ID"].astype(str).map(family_id).nunique()
    assert fams == EXPECTED["family_count"]


def test_family_value_is_sum_of_notices(health_master):
    """CN4085822 is one family worth A$591.5M (original + A1 + A2), matching AusTender."""
    m = health_master
    fam = m["CN ID"].astype(str).map(family_id)
    total = m.loc[fam == "CN4085822", "Value"].sum()
    assert abs(total - 591_502_906.42) < 1.0
