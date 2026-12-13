"""Model inputs. Everything here is known on the day the forecast is made, six weeks ahead.

Two columns in the data are NOT used, because they are only known after the day is over:
  - customers: the number of customers that day
  - sales on recent days inside the forecast period (so no "yesterday's sales" feature)
"""
import numpy as np
import pandas as pd

from . import config

CALENDAR = ["day_of_week", "day_of_month", "month", "week_of_year", "year"]
PLANNED = ["promo", "state_holiday", "school_holiday", "closed_yesterday", "closed_tomorrow", "promo2"]
STORE = ["store_type", "assortment", "competition_distance"]
HISTORY = ["store_average", "store_weekday_average", "store_promo_lift", "store_recent_average"]
FEATURES = CALENDAR + PLANNED + STORE + HISTORY

FEATURE_NAMES = {
    "day_of_week": "Day of the week", "day_of_month": "Day of the month", "month": "Month",
    "week_of_year": "Week of the year", "year": "Year", "promo": "Promotion running",
    "state_holiday": "Public holiday", "school_holiday": "School holiday",
    "closed_yesterday": "Store closed the day before", "closed_tomorrow": "Store closed the day after",
    "promo2": "Store is in the long-running coupon scheme", "store_type": "Store type",
    "assortment": "Assortment level", "competition_distance": "Distance to nearest competitor",
    "store_average": "Store's average daily sales", "store_weekday_average": "Store's average for this weekday",
    "store_promo_lift": "Store's usual promotion uplift", "store_recent_average": "Store's average over the last 8 weeks",
}


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar and opening-pattern columns. Opening days are planned, so neighbours' status is known ahead."""
    out = df.sort_values(["store", "date"]).copy()
    out["day_of_week"] = out["date"].dt.dayofweek          # 0 = Monday
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["year"] = out["date"].dt.year
    by_store = out.groupby("store")["open"]
    out["closed_yesterday"] = (by_store.shift(1) == 0).astype(int)
    out["closed_tomorrow"] = (by_store.shift(-1) == 0).astype(int)
    out["store_type"] = out["store_type"].map({"a": 0, "b": 1, "c": 2, "d": 3})
    out["assortment"] = out["assortment"].map({"a": 0, "b": 1, "c": 2})
    return out


def store_history(past: pd.DataFrame) -> dict:
    """Summaries of each store's sales, built ONLY from days before the forecast origin."""
    open_days = past[(past["open"] == 1) & (past["sales"] > 0)]
    recent_start = past["date"].max() - pd.Timedelta(weeks=config.RECENT_WEEKS)
    by_promo = open_days.groupby(["store", "promo"])["sales"].mean().unstack()
    return {
        "store_average": open_days.groupby("store")["sales"].mean(),
        "store_weekday_average": open_days.groupby(["store", "day_of_week"])["sales"].mean(),
        "store_promo_lift": (by_promo[1] / by_promo[0]).rename("store_promo_lift"),
        "store_recent_average": open_days[open_days["date"] > recent_start].groupby("store")["sales"].mean(),
    }


def add_history(df: pd.DataFrame, history: dict) -> pd.DataFrame:
    out = df.copy()
    out["store_average"] = out["store"].map(history["store_average"])
    weekday = history["store_weekday_average"].rename("store_weekday_average").reset_index()
    out = out.merge(weekday, on=["store", "day_of_week"], how="left")
    out["store_promo_lift"] = out["store"].map(history["store_promo_lift"])
    out["store_recent_average"] = out["store"].map(history["store_recent_average"])
    # A store that was shut for the whole recent period falls back to its long-run average.
    out["store_recent_average"] = out["store_recent_average"].fillna(out["store_average"])
    out["store_weekday_average"] = out["store_weekday_average"].fillna(out["store_average"])
    return out
