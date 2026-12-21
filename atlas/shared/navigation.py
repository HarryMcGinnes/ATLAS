"""Standard ATLAS navigation, used by every scope's generators.

Each dashboard generator calls apply_navigation() when it writes its HTML, so the
page is correct on the first build. Nothing is edited after the page is written.

To add a page to a scope, add it to SCOPES below. To show the Methodology link,
set methodology_ready to True once the Methodology page is built.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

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
