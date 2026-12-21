"""Schema contract: the Health master must keep the columns and types the dashboards depend on.

A change that removes or retypes one of these fails here, before any dashboard breaks.
Column names are the real names in the master. Nothing is renamed.
To change the contract, edit REQUIRED below in the same change as the code that needs it.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

DEFAULT_MASTER = Path("health/data/processed/master_health_contracts.parquet")

# column name -> expected kind: "text", "number", "bool", "date"
REQUIRED = {
    "CN ID": "text",
    "Agency": "text",
    "Agency Division": "text",
    "Agency Branch": "text",
    "Description": "text",
    "Category": "text",
    "Value": "number",
    "Financial Year": "text",
    "is_addressable": "bool",
    "is_accenture": "bool",
    "supplier_group": "text",
    "service_offering": "text",
    "cn_family_start_date": "date",
    "cn_family_end_date": "date",
    "cn_family_date_status": "text",
}

KIND_CHECK = {
    "text": lambda s: pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s),
    "number": pd.api.types.is_numeric_dtype,
    "bool": lambda s: pd.api.types.is_bool_dtype(s) or set(s.dropna().unique()) <= {True, False, "True", "False"},
    "date": pd.api.types.is_datetime64_any_dtype,
}


def contract_problems(df: pd.DataFrame) -> list[str]:
    """Return a list of problems. An empty list means the contract holds."""
    problems = []
    for name, kind in REQUIRED.items():
        if name not in df.columns:
            problems.append(f"missing column: {name!r}")
        elif not KIND_CHECK[kind](df[name]):
            problems.append(f"wrong type for {name!r}: expected {kind}, got {df[name].dtype}")
    return problems


@pytest.fixture(scope="session")
def master():
    path = Path(os.environ.get("ATLAS_HEALTH_MASTER", DEFAULT_MASTER))
    if not path.exists():
        pytest.skip(f"Health master not found: {path}")
    return pd.read_parquet(path)


def test_master_meets_schema_contract(master):
    problems = contract_problems(master)
    assert not problems, "\n".join(problems)


def test_contract_detects_missing_column():
    df = pd.DataFrame({"CN ID": ["CN1"]})
    problems = contract_problems(df)
    assert any("missing column: 'Value'" in p for p in problems)


def test_contract_detects_wrong_type():
    df = pd.DataFrame({name: [None] for name in REQUIRED})
    df["Value"] = ["not a number"]
    problems = contract_problems(df)
    assert any("wrong type for 'Value'" in p for p in problems)
