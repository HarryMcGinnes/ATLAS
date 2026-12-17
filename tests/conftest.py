"""Golden-value fixtures for ATLAS.

The master path is passed on the command line or via ATLAS_HEALTH_MASTER, so the
same tests run locally and in CI against whichever refresh artifact is supplied.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

DEFAULT_MASTER = Path("health/data/processed/master_health_contracts.parquet")


@pytest.fixture(scope="session")
def health_master() -> pd.DataFrame:
    path = Path(os.environ.get("ATLAS_HEALTH_MASTER", DEFAULT_MASTER))
    if not path.exists():
        pytest.skip(f"Health master not found: {path}")
    df = pd.read_parquet(path)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce").fillna(0)
    df["_addr"] = df["is_addressable"].fillna(False).astype(bool)
    df["_acc"] = df["is_accenture"].fillna(False).astype(bool)
    return df
