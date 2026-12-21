"""Check that every notice in the combined source belongs to exactly one scope.

Usage (from any folder, pyarrow and pandas installed):
    python scope-coverage.py "C:\\path\\to\\austender_combined.parquet"

Prints notices and value per scope, and confirms the total matches the file.
Reads only the Agency and Value columns. Changes nothing.
"""
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from atlas.scopes.scope import assign_scopes  # noqa: E402


def main(path: str) -> None:
    df = pd.read_parquet(path, columns=["Agency", "Value"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce").fillna(0)
    df["scope"] = assign_scopes(df["Agency"])
    report = df.groupby("scope").agg(notices=("Value", "size"), value_aud_m=("Value", lambda s: s.sum() / 1e6))
    print(report.round(1).to_string())
    total_rows = int(report["notices"].sum())
    print(f"\nTotal notices assigned: {total_rows:,} of {len(df):,}")
    assert total_rows == len(df), "some notices were not assigned to a scope"
    print("Partition check: PASS (every notice in exactly one scope)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('usage: scope-coverage.py "<parquet path>"')
    main(sys.argv[1])
