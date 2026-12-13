"""Two simple baselines and a gradient boosted model."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config, features


def baseline_weekday(past: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Baseline 1: the store's average for that weekday over the last 8 weeks."""
    recent = past[past["date"] > past["date"].max() - pd.Timedelta(weeks=config.RECENT_WEEKS)]
    table = recent.groupby(["store", "day_of_week"])["sales"].mean().rename("forecast").reset_index()
    fallback = past.groupby("store")["sales"].mean()
    merged = future[["store", "day_of_week"]].merge(table, on=["store", "day_of_week"], how="left")
    return merged["forecast"].fillna(future["store"].map(fallback).reset_index(drop=True)).to_numpy()


def baseline_weekday_promo(past: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Baseline 2: the store's average for that weekday, with and without a promotion, over the last year.

    This is roughly what a careful planner with a spreadsheet would do, so it is the one to beat.
    """
    recent = past[past["date"] > past["date"].max() - pd.Timedelta(days=364)]
    keys = ["store", "day_of_week", "promo"]
    table = recent.groupby(keys)["sales"].mean().rename("forecast").reset_index()
    merged = future[keys].merge(table, on=keys, how="left")
    return merged["forecast"].fillna(pd.Series(baseline_weekday(past, future))).to_numpy()


def fit_boosting(train: pd.DataFrame):
    """Gradient boosted trees on the log of sales.

    Working in logs means the model learns percentage effects ("a promotion adds 20%"),
    which suit stores of very different sizes better than euro amounts.
    """
    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=600,
        max_leaf_nodes=64,
        min_samples_leaf=50,
        categorical_features=[features.FEATURES.index("store_type"), features.FEATURES.index("assortment")],
        early_stopping=True,
        validation_fraction=0.1,
        random_state=config.SEED,
    )
    return model.fit(train[features.FEATURES], np.log1p(train["sales"]))


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.expm1(model.predict(df[features.FEATURES]))
