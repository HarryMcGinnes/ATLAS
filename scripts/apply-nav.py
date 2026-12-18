"""Apply the standard ATLAS navigation to every page in a scope's site folder.

Usage:
    python scripts/apply-nav.py <site_dir> <scope> "<refreshed label>"

Replaces any existing navigation on each HTML page with the standard bar:
brand, scope home, one link per dashboard, Methodology, and a refreshed line.
Links only point at pages that exist, so a missing Methodology page is not linked.
Running it twice gives the same result.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Same visual standard as the Federal Health site.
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

# Dashboard pages in display order: (file, nav label, page id).
DEFENCE_PAGES = [
    ("DefenceTAM.html", "TAM overview", "overview"),
    ("CompetitiveIntelligence.html", "Competitive intelligence", "compare"),
    ("ContractExplorer.html", "Contract explorer", "explorer"),
    ("ServiceOfferingGrowth.html", "Service offering growth", "growth"),
    ("Methodology.html", "Methodology", "methodology"),
]

SCOPES = {
    "defence": {"home_file": "index.html", "home_label": "Defence", "pages": DEFENCE_PAGES},
}

START = "<!--atlas-nav-start-->"
END = "<!--atlas-nav-end-->"
# Older navigation written by the Defence dashboards, removed once on the first run.
LEGACY_CSS = re.compile(r"<style>\s*\.atlas-nav\{.*?</style>", re.DOTALL)
LEGACY_NAV = re.compile(r"<nav class=\"atlas-nav\".*?</nav>", re.DOTALL)


def nav_block(scope: dict, current: str, existing: set[str], freshness: str) -> str:
    links = [("ATLAS home", "../", "atlas"), (scope["home_label"], scope["home_file"], "home")]
    links += [(label, f, ident) for f, label, ident in scope["pages"] if f in existing]
    items = "".join(
        f'<a href="{href}"' + (' aria-current="page"' if ident == current else "") + f">{label}</a>"
        for label, href, ident in links
    )
    meta = f'<div class="atlas-site-meta" aria-label="Data provenance">{freshness}</div>' if freshness else ""
    return (
        START
        + CSS
        + '<div class="atlas-site-top"><nav class="atlas-site-nav" aria-label="ATLAS navigation">'
        + '<a class="atlas-site-brand" href="../">ATLAS</a>'
        + f'<div class="atlas-site-links">{items}</div></nav>{meta}</div>'
        + END
    )


def apply_to_page(html: str, scope: dict, page_name: str, existing: set[str], freshness: str) -> str:
    if "<body>" not in html:
        raise SystemExit(f"Cannot place navigation: <body> missing in {page_name}")
    current = "home" if page_name == scope["home_file"] else next(
        (ident for f, _, ident in scope["pages"] if f == page_name), "")
    # Remove anything applied before: our marked block, and the older Defence bar and its styles.
    html = re.sub(re.escape(START) + ".*?" + re.escape(END), "", html, flags=re.DOTALL)
    html = LEGACY_CSS.sub("", html)
    html = LEGACY_NAV.sub("", html)
    # Styles and navigation sit together at the top of <body>, inside the marked block.
    return html.replace("<body>", "<body>" + nav_block(scope, current, existing, freshness), 1)


def main(site_dir: str, scope_name: str, freshness: str) -> None:
    if scope_name not in SCOPES:
        raise SystemExit(f"No navigation defined for scope '{scope_name}'")
    scope = SCOPES[scope_name]
    folder = Path(site_dir)
    pages = sorted(folder.glob("*.html"))
    existing = {p.name for p in pages}
    for path in pages:
        path.write_text(apply_to_page(path.read_text(encoding="utf-8"), scope, path.name, existing, freshness),
                        encoding="utf-8")
    print(f"Navigation applied to {len(pages)} pages in {folder}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit('usage: apply-nav.py <site_dir> <scope> "<refreshed label>"')
    main(sys.argv[1], sys.argv[2], sys.argv[3])
