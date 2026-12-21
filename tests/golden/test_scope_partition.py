"""Scope partition tests on synthetic agencies: every row in exactly one scope, renames follow their scope."""
import pandas as pd

from atlas.scopes.scope import assign_scopes


def test_every_row_gets_one_scope():
    agencies = pd.Series([
        "Australian Taxation Office",
        "Department of Health, Disability and Ageing",
        "Department of Defence",
        "Some Unlisted Agency",
    ])
    scopes = assign_scopes(agencies)
    assert len(scopes) == len(agencies)
    assert scopes.tolist() == ["ato", "health", "defence", "other_government"]


def test_historical_rename_follows_current_scope():
    # The alias file maps this historical name to a current Health agency.
    agencies = pd.Series(["Department of Health and Aged Care"])
    assert assign_scopes(agencies).tolist() == ["health"]


def test_blank_agency_is_residual_not_dropped():
    agencies = pd.Series(["", None])
    assert assign_scopes(agencies).tolist() == ["other_government", "other_government"]
