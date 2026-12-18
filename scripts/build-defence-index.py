"""Write a home page for the Defence site, linking every Defence dashboard that exists.

Usage: python scripts/build-defence-index.py docs/defence
"""
import sys
from pathlib import Path

PAGES = [
    ("DefenceTAM.html", "Defence TAM", "Addressable market by agency, with Accenture wins."),
    ("DefenceTAM_AllMarket.html", "Defence TAM: All Market", "Whole Defence market by agency."),
    ("CompetitiveIntelligence.html", "Competitive Intelligence", "Supplier positions and comparisons."),
    ("CompetitiveIntelligence_AllMarket.html", "Competitive Intelligence: All Market", "Supplier comparisons across the whole market."),
    ("ContractExplorer.html", "Contract Explorer", "Contract-level evidence and filters."),
    ("ServiceOfferingGrowth.html", "Service Offering Growth", "How Service Offering demand is changing."),
    ("ServiceOfferingGrowth_AllMarket.html", "Service Offering Growth: All Market", "Service Offering demand across the whole market."),
]


def main(site_dir: str) -> None:
    folder = Path(site_dir)
    available = [(f, t, d) for f, t, d in PAGES if (folder / f).exists()]
    if not available:
        raise SystemExit(f"No Defence dashboards found in {folder}; nothing to link.")

    cards = "\n".join(
        f'<a class="card" href="{f}"><h2>{t}</h2><p>{d}</p></a>' for f, t, d in available
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ATLAS | Defence</title>
<style>
body{{margin:0;font-family:Arial,Helvetica,sans-serif;background:#F6F8FB;color:#101828}}
.wrap{{max-width:1100px;margin:0 auto;padding:40px 28px}}
h1{{margin:0 0 6px;font-size:30px}}
.sub{{color:#667085;margin:0 0 28px;font-size:15px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}}
.card{{display:block;background:#fff;border:1px solid #E4E7EC;border-left:5px solid #A100FF;border-radius:14px;padding:18px 20px;text-decoration:none;color:inherit}}
.card:hover{{box-shadow:0 4px 14px rgba(16,24,40,.08)}}
.card h2{{margin:0 0 6px;font-size:17px}}
.card p{{margin:0;color:#667085;font-size:13px;line-height:1.45}}
</style></head>
<body><div class="wrap">
<h1>Defence</h1>
<p class="sub">Procurement dashboards for the Australian Defence market.</p>
<div class="grid">
{cards}
</div></div></body></html>"""
    (folder / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote Defence home page linking {len(available)} dashboards")


if __name__ == "__main__":
    main(sys.argv[1])
