from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_carbon(series: pd.Series) -> pd.Series:
    """Min-max normalization of carbon intensity values."""
    values = pd.to_numeric(series, errors="coerce")
    if values.empty:
        return values
    low = values.min()
    high = values.max()
    if np.isclose(high, low):
        return pd.Series(0.0, index=values.index)
    return (values - low) / (high - low)


def prepare_features(carbon_trace, window: int = 24):
    """Create a sliding-window feature matrix for model input."""
    if isinstance(carbon_trace, pd.DataFrame):
        values = carbon_trace["carbon_intensity"].astype(float).to_numpy()
    else:
        values = pd.to_numeric(carbon_trace, errors="coerce").astype(float).to_numpy()

    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.empty((0, window), dtype=np.float32)

    if window <= 1:
        return values.reshape(-1, 1)

    X = np.empty((len(values) - window + 1, window), dtype=np.float32)
    for idx in range(X.shape[0]):
        X[idx] = values[idx : idx + window]
    return X
