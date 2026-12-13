"""Download the two source files and join them into one row per store per day."""
import urllib.request

import pandas as pd

from . import config


def download():
    """Fetch the files once (about 38 MB). They are not stored in the repository."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    for name in config.FILES:
        target = config.RAW / name
        if not target.exists():
            print("Downloading", name)
            urllib.request.urlretrieve(config.SOURCE + name, target)


def load() -> pd.DataFrame:
    """Daily sales joined with what is known about each store."""
    download()
    sales = pd.read_csv(config.RAW / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    stores = pd.read_csv(config.RAW / "store.csv")
    return tidy(sales, stores)


def tidy(sales: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    df = sales.merge(stores, on="Store", how="left")
    df = df.rename(columns={
        "Store": "store", "Date": "date", "Sales": "sales", "Customers": "customers", "Open": "open",
        "Promo": "promo", "StateHoliday": "state_holiday", "SchoolHoliday": "school_holiday",
        "StoreType": "store_type", "Assortment": "assortment", "CompetitionDistance": "competition_distance",
        "Promo2": "promo2",
    })
    df["state_holiday"] = (df["state_holiday"] != "0").astype(int)
    keep = ["store", "date", "sales", "customers", "open", "promo", "state_holiday", "school_holiday",
            "store_type", "assortment", "competition_distance", "promo2"]
    return df[keep].sort_values(["store", "date"]).reset_index(drop=True)


def window(df: pd.DataFrame, origin: str):
    """Split around a forecast origin: everything before it, and the six weeks from it."""
    origin = pd.Timestamp(origin)
    end = origin + pd.Timedelta(days=config.HORIZON_DAYS)
    past = df[df["date"] < origin]
    future = df[(df["date"] >= origin) & (df["date"] < end)]
    return past, future


def trading(df: pd.DataFrame) -> pd.DataFrame:
    """Days a store was open and sold something. Closed days are known in advance and need no forecast."""
    return df[(df["open"] == 1) & (df["sales"] > 0)]


def summary(df: pd.DataFrame) -> dict:
    open_days = trading(df)
    return {
        "rows": int(len(df)),
        "stores": int(df["store"].nunique()),
        "first_day": str(df["date"].min().date()),
        "last_day": str(df["date"].max().date()),
        "trading_days": int(len(open_days)),
        "share_of_days_closed": round(float((df["open"] == 0).mean()), 4),
        "average_daily_sales_when_open": round(float(open_days["sales"].mean()), 0),
        "total_sales": round(float(df["sales"].sum()), 0),
    }
