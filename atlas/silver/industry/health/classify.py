"""Health silver step: select Health contracts and label their agency.

Membership comes from config/scopes/health.yaml through atlas/scopes/scope.py, so the
rule is defined in one place. Labels (agency_group) use the historical-rename aliases.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from atlas.scopes.scope import alias_labels, assign_scopes, key, load_scope  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/silver/core/austender_contracts.parquet",
    )
    parser.add_argument(
        "--output",
        default="data/silver/industry/health/health_contracts.parquet",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.input)

    agency_col = "01. Agency Name"
    raw_agency = df[agency_col].fillna("").astype(str)

    # Membership: defined once, in config/scopes/health.yaml.
    health_mask = assign_scopes(raw_agency).eq("health")
    health = df.loc[health_mask].copy()

    if health.empty:
        raise RuntimeError("Health filter returned zero contracts")

    # Labels: map each historical or current name to its canonical agency.
    labels = alias_labels(load_scope("health"))
    health["Agency Raw"] = raw_agency.loc[health.index]
    health["agency_group"] = raw_agency.loc[health.index].map(
        lambda name: labels.get(key(name), name)
    )

    unlabelled = health["agency_group"].isna()
    if unlabelled.any():
        raise RuntimeError("Health rows without an agency label")

    health["Agency"] = health["agency_group"]
    health["is_health_scope"] = True
    health["atlas_market"] = "Health"

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    health.to_parquet(output, index=False)

    print(f"Health contracts: {len(health):,}")
    print(f"Health value: A${health['Value'].sum()/1e9:,.3f}B")
    print(f"Accenture rows: {health['is_accenture'].sum():,}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
