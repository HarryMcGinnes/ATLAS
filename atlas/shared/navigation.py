"""Standard ATLAS navigation, used by every scope's generators.

Each dashboard generator calls apply_navigation() when it writes its HTML, so the
page is correct on the first build. Nothing is edited after the page is written.

To add a page to a scope, add it to SCOPES below. To show the Methodology link,
set methodology_ready to True once the Methodology page is built.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

SCOPES = {
    "health": {
        "home_file": "index.html",
        "home_label": "Federal Health",
        "pages": [
            ("AccentureHealthTAMOverview.html", "TAM overview", "overview"),
            ("HealthCompetitiveIntelligence.html", "Competitive intelligence", "compare"),
            ("HealthContractExplorer.html", "Contract explorer", "explorer"),
            ("HealthAgencyIntelligence.html", "Agency intelligence", "agency"),
        ],
        "methodology_file": "Methodology.html",
        "methodology_ready": True,
    },
    "defence": {
        "home_file": "index.html",
        "home_label": "Defence",
        "pages": [
            ("DefenceTAM.html", "TAM overview", "overview"),
            ("CompetitiveIntelligence.html", "Competitive intelligence", "compare"),
            ("ContractExplorer.html", "Contract explorer", "explorer"),
            ("ServiceOfferingGrowth.html", "Service offering growth", "growth"),
        ],
        "methodology_file": "Methodology.html",
        "methodology_ready": False,
    },
}

CSS = """<style id="atlas-nav-style">
.atlas-site-top{background:#11101c;color:#f8f7fc;font-family:Arial,Helvetica,sans-serif}
.atlas-site-nav{display:flex;gap:18px;align-items:center;justify-content:space-between;max-width:1500px;margin:auto;padding:14px 22px}
.atlas-site-brand{font-size:22px;font-weight:800;letter-spacing:.055em;color:white!important;text-decoration:none;white-space:nowrap}
.atlas-site-links{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.atlas-site-links a{font-size:13px;font-weight:700;color:#e8e3ef;text-decoration:none;padding:9px 12px;border-radius:9px;white-space:nowrap}
.atlas-site-links a:hover,.atlas-site-links a[aria-current=page]{background:#6730ad;color:#fff}
.atlas-site-links a:focus-visible{outline:2px solid #e9c9ff;outline-offset:2px}
.atlas-site-meta{max-width:1500px;margin:auto;padding:0 22px 12px;color:#cbc4d8;font-size:11px;line-height:1.4}
@media(max-width:850px){.atlas-site-nav{align-items:flex-start;flex-direction:column;gap:10px}.atlas-site-links a{padding:7px 9px}}
</style>"""


def refreshed_label() -> str:
    """Build time in Australian Eastern time, shown in the navigation."""
    now = datetime.now(ZoneInfo("Australia/Sydney"))
    return "Dashboard last refreshed: " + now.strftime("%d %b %Y %H:%M %Z")


def nav_block(scope: str, page: str, freshness: str | None = None) -> str:
    config = SCOPES[scope]
    links = [("ATLAS home", "../", "atlas"), (config["home_label"], config["home_file"], "home")]
    links += [(label, filename, ident) for filename, label, ident in config["pages"]]
    if config["methodology_ready"]:
        links.append(("Methodology", config["methodology_file"], "methodology"))
    items = "".join(
        f'<a href="{href}"' + (' aria-current="page"' if ident == page else "") + f">{label}</a>"
        for label, href, ident in links
    )
    return (
        '<div class="atlas-site-top"><nav class="atlas-site-nav" aria-label="ATLAS navigation">'
        '<a class="atlas-site-brand" href="../">ATLAS</a>'
        f'<div class="atlas-site-links">{items}</div></nav>'
        f'<div class="atlas-site-meta" aria-label="Data provenance">{freshness or refreshed_label()}</div>'
        "</div>"
    )


def apply_navigation(html: str, scope: str, page: str, freshness: str | None = None) -> str:
    """Return the page with the standard styles and navigation added."""
    if scope not in SCOPES:
        raise ValueError(f"No navigation defined for scope '{scope}'")
    if "</head>" not in html or "<body>" not in html:
        raise ValueError("Cannot place navigation: <head> or <body> missing")
    html = html.replace("</head>", CSS + "</head>", 1)
    return html.replace("<body>", "<body>" + nav_block(scope, page, freshness), 1)


def provenance_line(df: pd.DataFrame) -> str:
    """Expose provenance without mistaking HTML build time for source refresh time."""
    from datetime import datetime, timezone
    from html import escape
    import os

    from zoneinfo import ZoneInfo

    built = datetime.now(ZoneInfo("Australia/Sydney")).strftime("%d %b %Y %H:%M %Z")
    pieces = ["Dashboard last refreshed: " + built]
    reported = os.environ.get("ATLAS_DATA_REFRESHED_AT", "").strip()
    if not reported:
        for column in ("atlas_refresh_timestamp", "data_refresh_timestamp", "last_refreshed", "refresh_timestamp"):
            if column in df.columns:
                values = df[column].dropna().astype(str).str.strip()
                values = values[values.ne("")]
                if not values.empty:
                    reported = str(values.iloc[-1]); break
    if reported:
        stamp = pd.to_datetime(reported, errors="coerce", utc=True)
        if pd.notna(stamp):
            pieces.insert(0, "Data refreshed: " + stamp.strftime("%d %b %Y %H:%M UTC"))
        else:
            pieces.insert(0, "Data refreshed: " + reported)
    for column in ("05. Publish Date", "Publish Date"):
        if column in df.columns:
            source = df[column]
            if pd.api.types.is_datetime64_any_dtype(source):
                values = pd.to_datetime(source, errors="coerce")
            else:
                text = source.astype("string").str.strip()
                iso = text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}(?:[ T].*)?$", na=False)
                values = pd.Series(pd.NaT, index=source.index, dtype="datetime64[ns]")
                values.loc[iso] = pd.to_datetime(text.loc[iso], errors="coerce", format="ISO8601")
                values.loc[~iso] = pd.to_datetime(text.loc[~iso], errors="coerce", format="mixed", dayfirst=True)
            if values.notna().any():
                pieces.append("Latest source publication: " + values.max().strftime("%d %b %Y"))
                break
    return " · ".join(escape(p) for p in pieces)
