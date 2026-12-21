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


def key(name: object) -> str:
    """Matching key: case-insensitive, with extra spaces collapsed. Same rule as the Health filter."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    return " ".join(str(name).replace("\u00a0", " ").split()).lower()


def alias_map(cfg: dict) -> dict[str, str]:
    if "aliases" not in cfg:
        return {}
    df = pd.read_csv(REPO_ROOT / cfg["aliases"], dtype=str).dropna()
    return {key(src): key(dst) for src, dst in zip(df["source_agency"], df["canonical_agency"])}


def alias_labels(cfg: dict) -> dict[str, str]:
    """Map each historical or current name (matching key) to its canonical name, as written in config."""
    if "aliases" not in cfg:
        return {}
    df = pd.read_csv(REPO_ROOT / cfg["aliases"], dtype=str).dropna()
    return {key(src): dst.strip() for src, dst in zip(df["source_agency"], df["canonical_agency"])}


def canonical_agency(agency: pd.Series, aliases: dict[str, str]) -> pd.Series:
    keys = agency.map(key)
    return keys.map(lambda k: aliases.get(k, k))


def assign_scopes(agency: pd.Series, scopes_dir: Path = SCOPES_DIR) -> pd.Series:
    """Return the scope name for each row. Every row gets exactly one scope."""
    aliases: dict[str, str] = {}
    members: dict[str, set[str]] = {}
    for scope in NAMED_SCOPES:
        cfg = load_scope(scope, scopes_dir)
        members[scope] = {key(name) for name in agency_names(cfg)}
        aliases.update(alias_map(cfg))
    canon = canonical_agency(agency, aliases)

    def scope_of(name: str) -> str:
        for scope in NAMED_SCOPES:
            if name in members[scope]:
                return scope
        return RESIDUAL

    return canon.map(scope_of)
