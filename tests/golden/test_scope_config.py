"""Scope configuration tests: scopes must not overlap, and the residual scope must be defined.

These run without the data, so they are cheap enough for every commit.
"""
from pathlib import Path

import yaml

SCOPES_DIR = Path("config/scopes")


def load(name):
    return yaml.safe_load((SCOPES_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def agency_names(cfg):
    if "agency_list" in cfg:
        path = Path(cfg["agency_list"])
        return {
            line.strip()
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return set(cfg.get("agencies", []))


def test_all_scope_files_present():
    names = {p.stem for p in SCOPES_DIR.glob("*.yaml")}
    assert {"health", "defence", "ato", "other_government"} <= names


def test_health_and_ato_do_not_overlap():
    health = agency_names(load("health"))
    ato = agency_names(load("ato"))
    assert not (health & ato), health & ato


def test_residual_scope_excludes_every_named_scope():
    other = load("other_government")
    assert other.get("residual") is True
    assert set(other["exclude_scopes"]) >= {"health", "defence", "ato"}


def test_draft_scopes_are_not_live():
    for name in ["ato", "other_government"]:
        assert load(name)["status"] == "draft", name
