"""Scope configuration tests: named scopes must not overlap, and the residual scope must be defined.

These read config only, so they run on every commit without the data.
"""
from itertools import combinations
from pathlib import Path

import yaml

SCOPES_DIR = Path("config/scopes")
NAMED = ["health", "defence", "ato"]


def load(name):
    return yaml.safe_load((SCOPES_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def agency_names(cfg):
    if "agency_list" in cfg:
        return {
            line.strip()
            for line in Path(cfg["agency_list"]).read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return set(cfg.get("agencies", []))


def test_all_scope_files_present():
    names = {p.stem for p in SCOPES_DIR.glob("*.yaml")}
    assert {"health", "defence", "ato", "other_government"} <= names


def test_named_scopes_do_not_overlap():
    for a, b in combinations(NAMED, 2):
        shared = agency_names(load(a)) & agency_names(load(b))
        assert not shared, f"{a} and {b} share agencies: {sorted(shared)}"


def test_residual_scope_excludes_every_named_scope():
    other = load("other_government")
    assert other.get("residual") is True
    assert set(other["exclude_scopes"]) >= set(NAMED)


def test_draft_scopes_are_not_live():
    for name in ["ato", "other_government"]:
        assert load(name)["status"] == "draft", name
