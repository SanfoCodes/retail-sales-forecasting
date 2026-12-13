"""Forecast error measures."""
import numpy as np
import pandas as pd


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: total size of the misses as a share of total sales.

    The most readable measure for a business: "we were off by 9% of sales".
    """
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.abs(actual - forecast).sum() / actual.sum())


def rmspe(actual, forecast) -> float:
    """Root mean squared percentage error. Punishes large percentage misses; used in the original competition."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.sqrt(np.mean(((actual - forecast) / actual) ** 2)))


def bias(actual, forecast) -> float:
    """Total forecast against total actual. Positive = forecasting too high."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(forecast.sum() / actual.sum() - 1)


def all_measures(actual, forecast) -> dict:
    return {"wape": round(wape(actual, forecast), 4), "rmspe": round(rmspe(actual, forecast), 4), "bias": round(bias(actual, forecast), 4)}


def by_group(df: pd.DataFrame, column: str, forecast_columns: list) -> pd.DataFrame:
    """WAPE of each forecast within each group, for example by week ahead or by store type."""
    rows = []
    for name, g in df.groupby(column, observed=True):
        row = {column: name, "store_days": len(g), "sales": float(g["sales"].sum())}
        for col in forecast_columns:
            row[f"wape_{col}"] = round(wape(g["sales"], g[col]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def per_store(df: pd.DataFrame, forecast_column: str) -> pd.Series:
    """WAPE for each store across the whole forecast period."""
    g = df.assign(miss=(df["sales"] - df[forecast_column]).abs()).groupby("store")
    return g["miss"].sum() / g["sales"].sum()
