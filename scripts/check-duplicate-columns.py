"""Check how alternate columns compare with their primary column in the source file.

Usage (from any folder):
    python check-duplicate-columns.py "C:\\path\\to\\austender_combined.parquet"

Needs only pyarrow and pandas. The column pairs are listed below, so no other file is needed.
Nothing is changed.
"""
import sys

import pandas as pd

# (alternate column, primary column, concept)
PAIRS = [
    [
        "02. Contract Type",
        "Contract Type",
        "contract_type"
    ],
    [
        "05. Publish Date",
        "Publish Date",
        "publish_date"
    ],
    [
        "07. Start Date",
        "Start Date",
        "start_date"
    ],
    [
        "08. End Date",
        "End Date",
        "end_date"
    ],
    [
        "14. Description",
        "Description",
        "description"
    ],
    [
        "15. Category Type",
        "Category Type",
        "category_type"
    ],
    [
        "16. Category Code",
        "Category Code",
        "category_code"
    ],
    [
        "17. Category Title",
        "Category",
        "category"
    ],
    [
        "29. Supplier Name",
        "Supplier Name",
        "supplier_name"
    ],
    [
        "30. Supplier ABN",
        "Supplier ABN",
        "supplier_abn"
    ],
    [
        "48. Value",
        "Value",
        "value"
    ]
]


def same_values(a, b):
    """Equal per row. Two blanks count as equal. Numbers are compared to the cent."""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return ((a - b).abs() < 0.005) | (a.isna() & b.isna())
    left = a.astype("string").fillna("").str.strip()
    right = b.astype("string").fillna("").str.strip()
    return left.eq(right)


def main(path):
    df = pd.read_parquet(path)
    print(f"Rows: {len(df):,}")
    for alt, prim, concept in PAIRS:
        if alt not in df.columns or prim not in df.columns:
            print(f"SKIP {alt!r}: column not found in file")
            continue
        match = same_values(df[alt], df[prim])
        mismatches = int((~match).sum())
        print(f"[{concept}] {alt!r} vs {prim!r}: {len(df) - mismatches:,} equal, {mismatches:,} differ")
        if mismatches:
            print(df.loc[~match, [alt, prim]].head(5).to_string())
        print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('usage: check-duplicate-columns.py "<parquet path>"')
    main(sys.argv[1])
