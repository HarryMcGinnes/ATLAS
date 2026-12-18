"""Check a built scope's site before it is uploaded.

Usage: python scripts/validate-scope.py <health|defence>
Fails loudly on a missing page, a tiny page, or any published data file.
"""
import sys
from pathlib import Path

REQUIRED = {
    "health": [
        "index.html",
        "AccentureHealthTAMOverview.html",
        "AccentureHealthTAMOverview_AllMarket.html",
        "AccentureHealthTAMOverview_TAMLabour.html",
        "HealthCompetitiveIntelligence.html",
        "HealthAgencyIntelligence.html",
        "HealthContractExplorer.html",
    ],
    "defence": None,  # any four or more HTML pages
}


def main(scope: str) -> None:
    folder = Path("docs") / scope
    if not folder.exists():
        raise SystemExit(f"Missing site folder: {folder}")
    required = REQUIRED[scope]
    if required:
        missing = [name for name in required if not (folder / name).exists()]
        if missing:
            raise SystemExit(f"Missing {scope} pages: {missing}")
    else:
        pages = list(folder.glob("*.html"))
        if len(pages) < 4:
            raise SystemExit(f"Expected at least 4 {scope} pages, found {len(pages)}")
    for path in folder.glob("*.html"):
        print(f"{path.name}: {path.stat().st_size / 1024:,.1f} KB")
    for path in folder.glob("*.html"):
        if path.name != "index.html" and path.stat().st_size < 5 * 1024:            raise SystemExit(f"Page too small: {path.name}")
    stray = [p.name for p in folder.rglob("*") if p.suffix in {".csv", ".parquet"}]
    if stray:
        raise SystemExit(f"Data files found in published folder: {stray}")
    print(f"{scope}: site validation PASS ({len(list(folder.glob('*.html')))} pages)")


if __name__ == "__main__":
    main(sys.argv[1])
