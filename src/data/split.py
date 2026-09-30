from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20

def make_frozen_split(df: pd.DataFrame):
    """Return reproducible stratified train/test row positions."""
    positions = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        positions,
        test_size=TEST_SIZE,
        stratify=df["Churn"],
        random_state=RANDOM_STATE,
    )
    return np.sort(train_idx), np.sort(test_idx)
