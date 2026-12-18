"""Build the Defence site home page, matching the Federal Health home layout.

Usage:
    python scripts/build-defence-index.py <site_dir> [--input <master>]

Reads the canonical Defence master and writes <site_dir>/index.html with:
  - the shared ATLAS navigation bar (same markup as the Defence dashboards)
  - a market snapshot with an Accenture TAM / All Defence Market switch
  - links to every Defence dashboard that exists in <site_dir>

Rules match defence/dashboards/DefenceTAM.py:
  - TAM is is_addressable == True. No reclassification happens here.
  - Accenture is is_accenture, which must agree with supplier_group == "Accenture".
  - Contracts are counted as families (original notice plus amendments).
  - Values are the recorded Value column. Amendments are signed changes, so the
    notices of a family sum to its current contract value.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

VALUE_COL = "Value"
CN_ID_COL = "CN ID"
AGENCY_COL = "Agency"
DEFAULT_MASTER = "defence/data/processed/master_defence_contracts.parquet"

# Dashboards the home page links to, in display order. Only those that exist are shown.
DASHBOARDS = [
    ("DefenceTAM.html", "Defence TAM", "Addressable market by agency, with Accenture wins."),
    ("DefenceTAM_AllMarket.html", "Defence TAM: All Market", "Whole Defence market by agency."),
    ("CompetitiveIntelligence.html", "Competitive Intelligence", "Supplier positions and comparisons."),
    ("CompetitiveIntelligence_AllMarket.html", "Competitive Intelligence: All Market", "Supplier comparisons across the whole market."),
    ("ContractExplorer.html", "Contract Explorer", "Contract-level evidence and filters."),
    ("ServiceOfferingGrowth.html", "Service Offering Growth", "How Service Offering demand is changing."),
    ("ServiceOfferingGrowth_AllMarket.html", "Service Offering Growth: All Market", "Service Offering demand across the whole market."),
]

# Same markup and CSS as atlas_navigation() in the Defence dashboards, so the bar matches exactly.
NAV_CSS = """<style>
    .atlas-nav{display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:13px max(22px,calc((100vw - 1480px)/2));background:#101018;color:white;font:600 13px Arial,Helvetica,sans-serif}
    .atlas-nav a{color:#e9e9f1;text-decoration:none;padding:7px 9px;border-radius:7px}
    .atlas-nav a:hover,.atlas-nav a[aria-current=page]{background:#3d2456;color:white}
    .atlas-nav .atlas-brand{font-size:21px;font-weight:800;letter-spacing:.06em;color:white;margin-right:auto}
    </style>"""


def nav_html(site: str = "/ATLAS/") -> str:
    current = ' aria-current="page"'
    return (
        '<nav class="atlas-nav" aria-label="ATLAS navigation">'
        f'<a class="atlas-brand" href="{site}">ATLAS</a>'
        f'<a href="{site}">Home</a>'
        f'<a href="{site}defence/"{current}>Defence</a>'
        f'<a href="{site}health/">Federal Health</a>'
        "</nav>"
    )


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna(False).astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def load_master(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Defence master not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, low_memory=False)
    else:
        df = pd.read_parquet(path)
    required = {VALUE_COL, CN_ID_COL, AGENCY_COL, "is_addressable", "supplier_group"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Defence master missing columns: {missing}")

    out = df.copy()
    out[VALUE_COL] = pd.to_numeric(out[VALUE_COL], errors="coerce").fillna(0.0)
    out["is_addressable"] = _as_bool(out["is_addressable"])
    if "is_accenture" in out.columns:
        out["is_accenture"] = _as_bool(out["is_accenture"])
    else:
        out["is_accenture"] = out["supplier_group"].astype(str).eq("Accenture")
    out["_family"] = (
        out[CN_ID_COL].astype(str).str.strip().str.upper().str.replace(r"-A\d+$", "", regex=True)
    )
    return out


def snapshot(df: pd.DataFrame) -> dict:
    """Figures for one market scope. Contracts are counted as families."""
    if df.empty:
        return {"value": 0.0, "contracts": 0, "accenture": 0.0, "agencies": 0}
    return {
        "value": float(df[VALUE_COL].sum()),
        "contracts": int(df["_family"].nunique()),
        "accenture": float(df.loc[df["is_accenture"], VALUE_COL].sum()),
        "agencies": int(df[AGENCY_COL].nunique()),
    }


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1e9:
        return f"{sign}A${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}A${v / 1e6:.1f}M"
    return f"{sign}A${v:,.0f}"


def cards_html(site_dir: Path) -> str:
    cards = []
    for filename, title, blurb in DASHBOARDS:
        if (site_dir / filename).exists():
            cards.append(
                f'<a class="card" href="{html.escape(filename)}">'
                f"<h2>{html.escape(title)}</h2><p>{html.escape(blurb)}</p></a>"
            )
    if not cards:
        raise SystemExit(f"No Defence dashboards found in {site_dir}; nothing to link.")
    return "\n".join(cards)


PAGE_CSS = """
body{margin:0;font-family:Arial,Helvetica,sans-serif;background:#F6F8FB;color:#101828}
.wrap{max-width:1480px;margin:0 auto;padding:28px 28px 48px}
.eyebrow{color:#7535AC;font-size:12px;font-weight:900;letter-spacing:.13em;text-transform:uppercase;margin:0 0 10px}
.hero{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:36px;align-items:end;margin:18px 0 26px}
h1{margin:0;font-size:40px;line-height:1.1}
.lede{margin:0;color:#475467;font-size:17px;line-height:1.5}
.panel{background:#fff;border:1px solid #E4E7EC;border-radius:16px;padding:24px;margin-bottom:22px}
.panel-head{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;margin-bottom:18px}
.panel h2{margin:0 0 4px;font-size:22px}
.panel-head p{margin:0;color:#667085;font-size:14px}
.switch{display:flex;gap:5px;background:#F1F2F6;padding:6px;border-radius:14px}
.switch button{border:0;background:transparent;color:#344054;padding:12px 20px;border-radius:10px;font:700 14px Arial,Helvetica,sans-serif;cursor:pointer;white-space:nowrap}
.switch button[aria-pressed="true"]{background:#A100FF;color:#fff}
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.stat{background:#F9FAFB;border:1px solid #E4E7EC;border-radius:14px;padding:16px 18px}
.stat-label{color:#667085;font-size:12px;margin-bottom:8px}
.stat-value{font-size:28px;font-weight:800;line-height:1.1}
.stat-sub{color:#667085;font-size:12px;margin-top:6px}
.section-title{font-size:20px;margin:6px 0 14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px}
.card{display:block;background:#fff;border:1px solid #E4E7EC;border-left:5px solid #A100FF;border-radius:14px;padding:18px 20px;text-decoration:none;color:inherit}
.card:hover{box-shadow:0 4px 14px rgba(16,24,40,.08)}
.card h2{margin:0 0 6px;font-size:17px}
.card p{margin:0;color:#667085;font-size:13px;line-height:1.45}
@media(max-width:1000px){.hero{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}}
@media(max-width:650px){.stats{grid-template-columns:1fr}.switch{width:100%}.switch button{flex:1;padding:12px 8px;font-size:12px}}
"""

PAGE_JS = """
function money(v){
  const a=Math.abs(v), sign=v<0?'-':'';
  if(a>=1e9) return sign+'A$'+(a/1e9).toFixed(2)+'B';
  if(a>=1e6) return sign+'A$'+(a/1e6).toFixed(1)+'M';
  return sign+'A$'+Math.round(a).toLocaleString('en-AU');
}
function setScope(scope){
  const s=SNAP[scope];
  document.getElementById('sValue').textContent=money(s.value);
  document.getElementById('sContracts').textContent=s.contracts.toLocaleString('en-AU');
  document.getElementById('sAccenture').textContent=money(s.accenture);
  document.getElementById('sAgencies').textContent=s.agencies.toLocaleString('en-AU');
  document.querySelectorAll('.switch button').forEach(b=>
    b.setAttribute('aria-pressed',String(b.dataset.scope===scope)));
}
document.querySelectorAll('.switch button').forEach(b=>
  b.addEventListener('click',()=>setScope(b.dataset.scope)));
setScope('tam');
"""


def page_html(tam: dict, everything: dict, site_dir: Path) -> str:
    snap_json = json.dumps({"tam": tam, "all": everything}, ensure_ascii=False)
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>ATLAS | Defence</title>\n"
        + NAV_CSS
        + "\n<style>"
        + PAGE_CSS
        + "</style></head>\n<body>\n"
        + nav_html()
        + """
<div class="wrap">
  <div class="hero">
    <div>
      <p class="eyebrow">Defence intelligence / home</p>
      <h1>Where is the Defence market moving?</h1>
    </div>
    <p class="lede">Explore Australian Defence procurement through Accenture's addressable market, competitor positioning, Service Offering demand and individual contract evidence.</p>
  </div>

  <section class="panel">
    <div class="panel-head">
      <div>
        <h2>Defence market snapshot</h2>
        <p>Historical AusTender contract values, not annual budget expenditure.</p>
      </div>
      <div class="switch" role="group" aria-label="Market scope">
        <button type="button" data-scope="tam" aria-pressed="true">Accenture TAM</button>
        <button type="button" data-scope="all" aria-pressed="false">All Defence Market</button>
      </div>
    </div>
    <div class="stats">
      <div class="stat"><div class="stat-label">Selected market value</div><div class="stat-value" id="sValue">-</div><div class="stat-sub">Aggregate recorded contract value</div></div>
      <div class="stat"><div class="stat-label">Contracts</div><div class="stat-value" id="sContracts">-</div><div class="stat-sub">Families: original notice plus amendments</div></div>
      <div class="stat"><div class="stat-label">Accenture awards</div><div class="stat-value" id="sAccenture">-</div><div class="stat-sub">Value in selected market</div></div>
      <div class="stat"><div class="stat-label">Defence agencies</div><div class="stat-value" id="sAgencies">-</div><div class="stat-sub">Agencies with contracts</div></div>
    </div>
  </section>

  <h2 class="section-title">Explore the dashboards</h2>
  <div class="grid">
"""
        + cards_html(site_dir)
        + """
  </div>
</div>
<script>
const SNAP = """
        + snap_json
        + ";\n"
        + PAGE_JS
        + """
</script>
</body></html>
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Defence site home page.")
    parser.add_argument("site_dir", help="Output folder, e.g. docs/defence")
    parser.add_argument("--input", default=DEFAULT_MASTER, help="Canonical Defence master (parquet or csv).")
    args = parser.parse_args()

    site_dir = Path(args.site_dir)
    site_dir.mkdir(parents=True, exist_ok=True)

    df = load_master(Path(args.input))
    tam = snapshot(df[df["is_addressable"]])
    everything = snapshot(df)

    out = site_dir / "index.html"
    out.write_text(page_html(tam, everything, site_dir), encoding="utf-8")
    print(
        f"Defence home page: TAM {money(tam['value'])} | wins {money(tam['accenture'])} "
        f"| {tam['contracts']:,} contracts -> {out}"
    )


if __name__ == "__main__":
    main()
