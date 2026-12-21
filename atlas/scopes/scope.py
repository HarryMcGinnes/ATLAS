"""Scope membership, read from config/scopes/<scope>.yaml.

Every notice belongs to exactly one scope:
  - named scopes (health, defence, ato) claim the agencies listed in their config
  - other_government is the residual: whatever no named scope claims

Agency names are canonicalised with config/health/agency_aliases.csv (historical renames)
before matching, so a renamed agency lands in the same scope as its current name.

Defence membership is also governed by its division and domain lookups in the Defence
master. The agency names here are used for overlap checks and coverage only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPES_DIR = REPO_ROOT / "config" / "scopes"
NAMED_SCOPES = ["health", "defence", "ato"]
RESIDUAL = "other_government"


def load_scope(name: str, scopes_dir: Path = SCOPES_DIR) -> dict:
    return yaml.safe_load((scopes_dir / f"{name}.yaml").read_text(encoding="utf-8"))


def agency_names(cfg: dict) -> set[str]:
    if "agency_list" in cfg:
        path = REPO_ROOT / cfg["agency_list"]
        return {
            line.strip()
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return set(cfg.get("agencies", []))


def alias_map(cfg: dict) -> dict[str, str]:
    if "aliases" not in cfg:
        return {}
    df = pd.read_csv(REPO_ROOT / cfg["aliases"], dtype=str).dropna()
    return dict(zip(df["source_agency"].str.strip(), df["canonical_agency"].str.strip()))


def canonical_agency(agency: pd.Series, aliases: dict[str, str]) -> pd.Series:
    cleaned = agency.fillna("").astype(str).str.strip()
    return cleaned.map(lambda name: aliases.get(name, name))


def assign_scopes(agency: pd.Series, scopes_dir: Path = SCOPES_DIR) -> pd.Series:
    """Return the scope name for each row. Every row gets exactly one scope."""
    aliases: dict[str, str] = {}
    members: dict[str, set[str]] = {}
    for scope in NAMED_SCOPES:
        cfg = load_scope(scope, scopes_dir)
        members[scope] = agency_names(cfg)
        aliases.update(alias_map(cfg))
    canon = canonical_agency(agency, aliases)

    def scope_of(name: str) -> str:
        for scope in NAMED_SCOPES:
            if name in members[scope]:
                return scope
        return RESIDUAL

    return canon.map(scope_of)
