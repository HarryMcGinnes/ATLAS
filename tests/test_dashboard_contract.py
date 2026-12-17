"""Dashboard contract tests: the generated site must keep its required structure.

These run on built HTML in docs/ and catch regressions in pages that the data tests
cannot see (missing sections, removed controls, wrong market labels).
"""
from pathlib import Path

import pytest

SITE = Path("docs/health")
REQUIRED_FILES = [
    "index.html",
    "AccentureHealthTAMOverview.html",
    "AccentureHealthTAMOverview_AllMarket.html",
    "AccentureHealthTAMOverview_TAMLabour.html",
    "HealthCompetitiveIntelligence.html",
    "HealthAgencyIntelligence.html",
    "HealthContractExplorer.html",
]


@pytest.fixture(scope="session")
def site():
    if not SITE.exists():
        pytest.skip("docs/health not built")
    return SITE


def test_required_pages_exist(site):
    missing = [f for f in REQUIRED_FILES if not (site / f).exists()]
    assert not missing, f"missing pages: {missing}"


def test_no_data_files_published(site):
    """Audit CSVs and parquet must not be published (see phase 0 site rule)."""
    stray = [p.name for p in site.rglob("*") if p.suffix in {".csv", ".parquet"}]
    assert not stray, stray


def test_market_switch_has_three_options(site):
    for name in ["AccentureHealthTAMOverview.html", "AccentureHealthTAMOverview_AllMarket.html"]:
        html = (site / name).read_text(encoding="utf-8")
        assert html.count('class="atlas-market-choice') == 3, name


def test_tam_pages_share_fy_window_labels(site):
    tam = (site / "AccentureHealthTAMOverview.html").read_text(encoding="utf-8")
    allm = (site / "AccentureHealthTAMOverview_AllMarket.html").read_text(encoding="utf-8")
    label = "Last 3 FY (2024-2025 to 2026-2027)"
    assert label in tam and label in allm


def test_agency_chart_units_are_millions(site):
    html = (site / "AccentureHealthTAMOverview.html").read_text(encoding="utf-8")
    assert "Recorded contract value (A$ millions)" in html
    assert "A$ billions)" not in html
