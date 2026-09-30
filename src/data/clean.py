from pathlib import Path
import numpy as np
import pandas as pd

CHARGE_COLUMNS = [
    "Total day charge",
    "Total eve charge",
    "Total night charge",
    "Total intl charge",
]

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Phase 2 deterministic cleaning decisions."""
    out = df.copy()

    out["Churn"] = out["Churn"].astype(int)

    for col in ["International plan", "Voice mail plan"]:
        out[col] = out[col].map({"Yes": 1, "No": 0}).astype(int)

    out["Area code"] = out["Area code"].astype(str).astype("category")

    out.insert(0, "customer_row", np.arange(len(out), dtype=int))

    out["total_charge"] = out[CHARGE_COLUMNS].sum(axis=1)

    return out

def load_and_clean(path: str | Path) -> pd.DataFrame:
    return clean_data(pd.read_csv(path))
