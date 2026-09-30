"""Reusable Phase 3 descriptive churn analysis helpers."""
import pandas as pd
import numpy as np

def churn_rate_table(df, group_col):
    out = df.groupby(group_col)["Churn"].agg(n="size", churned="sum").reset_index()
    out["retained"] = out["n"] - out["churned"]
    out["churn_rate"] = out["churned"] / out["n"]
    return out.sort_values("churn_rate", ascending=False)

def usage_decile_table(df, column, q=10):
    tmp = df.copy()
    key = f"{column}_decile"
    tmp[key] = pd.qcut(tmp[column].rank(method="first"), q, labels=False) + 1
    return churn_rate_table(tmp, key)
