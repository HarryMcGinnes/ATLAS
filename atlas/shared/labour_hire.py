"""Labour-hire definition, shared by every Health page that uses it.

Moved unchanged from HealthAgencyIntelligence.py and HealthContractExplorer.py.
"""
import pandas as pd


def labour_hire_mask(df: pd.DataFrame) -> pd.Series:
    import re
    category = df['Category'].fillna('').astype(str) if 'Category' in df else pd.Series('', index=df.index)
    description = df['Description'].fillna('').astype(str) if 'Description' in df else pd.Series('', index=df.index)
    category_signal = category.str.contains(
        r'temporary\s+personnel\s+services?|labou?r\s+hire|staff\s+augmentation|'
        r'contractor\s+personnel|personnel\s+placement', case=False, regex=True, na=False
    )
    description_signal = description.str.contains(
        r'labou?r[\s-]+hire|staff[\s-]+augmentation|workforce[\s-]+augmentation|'
        r'contractor[\s-]+resourc(?:e|es|ing)|contract[\s-]+personnel|'
        r'temporary[\s-]+personnel|(?:provision|supply|engagement)\s+of\s+'
        r'(?:ict\s+|it\s+|specialist\s+)?(?:contractors?|temporary\s+staff|personnel)',
        case=False, regex=True, na=False
    )
    return (category_signal | description_signal).astype(bool)

