"""Assemble the full GitHub Pages site from per-scope parts.

Usage: python scripts/assemble-site.py <parts_dir>
  parts_dir contains site-part-<scope>/ folders (one per scope that was built).

Rules:
  - Only scopes whose config status is 'live' are published.
  - Every live scope must have a part, or the deploy fails. A missing part would
    otherwise remove that scope's pages from the live site.
  - docs/index.html (the landing page) comes from the repository.
"""
import shutil
import sys
from pathlib import Path

import yaml

SCOPES_DIR = Path("config/scopes")


def live_scopes() -> list[str]:
    live = []
    for path in sorted(SCOPES_DIR.glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if cfg.get("status") == "live":
            live.append(cfg["scope"])
    return live


def main(parts_dir: str) -> None:
    parts = Path(parts_dir)
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    if not (docs / "index.html").exists():
        raise SystemExit("Landing page missing: docs/index.html")

    for scope in live_scopes():
        part = parts / f"site-part-{scope}"
        if not part.exists():
            raise SystemExit(f"Live scope '{scope}' has no site part. Refusing to deploy a partial site.")
        target = docs / scope
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(part, target)
        print(f"Assembled {scope}: {len(list(target.glob('*.html')))} HTML pages")
    print(f"Assembled live scopes: {live_scopes()}")


if __name__ == "__main__":
    main(sys.argv[1])
