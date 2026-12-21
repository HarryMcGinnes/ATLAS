"""Compare the two financial-year bases on the source file, before and after the change.

Usage (from any folder, pyarrow and pandas installed):
    python check-fy-basis.py "C:\\path\\to\\austender_combined.parquet"

OLD basis: the 'Publish Date' column as currently built (the signing date).
NEW basis: '05. Publish Date' (AusTender's publish date), parsed day-first.
The family rule is applied to both: an amendment takes its original notice's year.
Nothing is changed by this script.
"""
import sys

import pandas as pd


def fy_label(ts: pd.Series) -> pd.Series:
    start = ts.dt.year.where(ts.dt.month >= 7, ts.dt.year - 1)
    return start.astype("Int64")


def family_year(df: pd.DataFrame, year: pd.Series) -> pd.Series:
    root = df["CN ID"].astype(str).str.upper().str.replace(r"-A\d+$", "", regex=True)
    original = df["CN ID"].astype(str).str.upper().eq(root)
    orig_year = year.where(original).groupby(root).transform("first")
    fallback = year.groupby(root).transform("first")
    return orig_year.combine_first(fallback)


def main(path):
    df = pd.read_parquet(path, columns=["CN ID", "Publish Date", "05. Publish Date", "Value", "is_accenture"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce").fillna(0)
    acc = df["is_accenture"].astype(str).eq("True")

    old_ts = pd.to_datetime(df["Publish Date"], errors="coerce")
    new_ts = pd.to_datetime(df["05. Publish Date"], dayfirst=True, errors="coerce")
    old_year = fy_label(old_ts)
    new_year = fy_label(new_ts)
    old_fam = family_year(df, old_year)
    new_fam = family_year(df, new_year)

    print(f"Notices: {len(df):,}")
    print(f"Notices with a financial year:  old {old_year.notna().sum():,}  |  new {new_year.notna().sum():,}")
    root = df["CN ID"].astype(str).str.upper().str.replace(r"-A\d+$", "", regex=True)
    print(f"Families with a year (family rule): old {old_fam.notna().groupby(root).any().sum():,}"
          f"  |  new {new_fam.notna().groupby(root).any().sum():,}")
    print()
    last3 = [2024, 2025, 2026]
    print("Accenture wins, last three financial years 2024-25 to 2026-27 (family rule):")
    print(f"  old basis: A${df.loc[acc & old_fam.isin(last3), 'Value'].sum()/1e6:,.1f}M")
    print(f"  new basis: A${df.loc[acc & new_fam.isin(last3), 'Value'].sum()/1e6:,.1f}M")
    print()
    print("Accenture wins by financial year, new basis (A$M):")
    by = df.loc[acc].assign(fy=new_fam[acc]).groupby("fy")["Value"].sum().div(1e6).round(1)
    print(by.to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('usage: check-fy-basis.py "<parquet path>"')
    main(sys.argv[1])
