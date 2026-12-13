"""Run the whole project: data -> features -> backtest -> final six-week forecast -> reports.

    python run_pipeline.py
"""
import json

import numpy as np
import pandas as pd

from src import config, data, features, metrics, models, plots

GREY, BLUE, ORANGE = "#9a9a9a", plots.BLUE, plots.ORANGE
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def forecast_from(df: pd.DataFrame, origin: str):
    """Forecast the six weeks starting at `origin`, using only data from before it."""
    past, future = data.window(df, origin)
    history = features.store_history(past)
    train = features.add_history(data.trading(past), history)
    future = features.add_history(data.trading(future), history)
    model = models.fit_boosting(train)
    future = future.assign(
        baseline_weekday=models.baseline_weekday(train, future),
        baseline_weekday_promo=models.baseline_weekday_promo(train, future),
        model=models.predict(model, future),
    )
    return model, train, future


def main():
    config.REPORTS.mkdir(exist_ok=True)
    df = features.add_calendar(data.load())
    results = {"data": data.summary(df)}
    print(json.dumps(results["data"], indent=2))
    approaches = ["baseline_weekday", "baseline_weekday_promo", "model"]

    # 1. What the data shows (before the test period only)
    past, _ = data.window(df, config.TEST_ORIGIN)
    open_days = data.trading(past)
    weekly = past.set_index("date")["sales"].resample("W").sum().iloc[1:-1]
    plots.weekly_sales(weekly, "01_weekly_sales.png")
    by_day = open_days.groupby(["day_of_week", "promo"])["sales"].mean().unstack()
    results["promotion"] = {
        "average_sales_promo_days": round(float(open_days.loc[open_days["promo"] == 1, "sales"].mean()), 0),
        "average_sales_other_days": round(float(open_days.loc[open_days["promo"] == 0, "sales"].mean()), 0),
        "uplift_by_weekday": {WEEKDAYS[d]: round(float(by_day.loc[d, 1] / by_day.loc[d, 0] - 1), 3) for d in range(5)},
    }
    plots.grouped_bars(WEEKDAYS[:5], [("No promotion", list(by_day.loc[:4, 0]), GREY), ("Promotion", list(by_day.loc[:4, 1]), BLUE)],
                       "Average sales per store on weekdays, with and without a promotion", "Promotions run Monday to Friday", "Average daily sales (euros)", "02_promotion_by_weekday.png", fmt="{:,.0f}")

    # 2. Backtest: repeat the six-week forecast from three different starting points
    origins = config.BACKTEST_ORIGINS + [config.TEST_ORIGIN]
    backtest = []
    for origin in origins:
        model, train, future = forecast_from(df, origin)
        row = {"forecast_start": origin, "train_store_days": int(len(train)), "forecast_store_days": int(len(future))}
        for name in approaches:
            for measure, value in metrics.all_measures(future["sales"], future[name]).items():
                row[f"{measure}_{name}"] = value
        backtest.append(row)
        print(row)
    backtest = pd.DataFrame(backtest)
    backtest.to_csv(config.REPORTS / "backtest.csv", index=False)
    results["backtest"] = backtest.to_dict(orient="records")
    labels = [pd.Timestamp(o).strftime("From %d %b %Y") for o in origins]
    plots.grouped_bars(labels, [("Weekday average", list(backtest["wape_baseline_weekday"] * 100), GREY), ("Weekday and promotion average", list(backtest["wape_baseline_weekday_promo"] * 100), ORANGE), ("Model", list(backtest["wape_model"] * 100), BLUE)],
                       "Forecast error over three six-week periods", "Six-week period forecast (the last one is the final test)", "Error as a share of sales (%)", "03_backtest.png")

    # 3. The final test period in detail (the last `model`, `train`, `future` are from TEST_ORIGIN)
    test = future
    results["test"] = {
        "period": [str(test["date"].min().date()), str(test["date"].max().date())],
        "stores": int(test["store"].nunique()),
        "store_days": int(len(test)),
        "total_sales": round(float(test["sales"].sum()), 0),
        **{name: metrics.all_measures(test["sales"], test[name]) for name in approaches},
    }

    test = test.assign(week_ahead=((test["date"] - pd.Timestamp(config.TEST_ORIGIN)).dt.days // 7 + 1))
    by_week = metrics.by_group(test, "week_ahead", ["baseline_weekday_promo", "model"])
    by_week.to_csv(config.REPORTS / "error_by_week_ahead.csv", index=False)
    plots.grouped_bars([f"Week {w}" for w in by_week["week_ahead"]], [("Weekday and promotion average", list(by_week["wape_baseline_weekday_promo"] * 100), ORANGE), ("Model", list(by_week["wape_model"] * 100), BLUE)],
                       "Forecast error by how far ahead the forecast is (test period)", "Weeks ahead", "Error as a share of sales (%)", "04_error_by_week_ahead.png")

    type_names = {0: "a", 1: "b", 2: "c", 3: "d"}
    by_type = metrics.by_group(test.assign(store_type_name=test["store_type"].map(type_names)), "store_type_name", ["baseline_weekday_promo", "model"])
    by_type["stores"] = test.assign(t=test["store_type"].map(type_names)).groupby("t")["store"].nunique().to_numpy()
    by_type.to_csv(config.REPORTS / "error_by_store_type.csv", index=False)
    by_promo = metrics.by_group(test.assign(day=test["promo"].map({0: "No promotion", 1: "Promotion"})), "day", ["baseline_weekday_promo", "model"])
    by_promo.to_csv(config.REPORTS / "error_by_promotion.csv", index=False)

    # Chain total per day: what head office plans from
    daily = test.groupby("date")[["sales", "model", "baseline_weekday_promo"]].sum()
    daily.round(0).to_csv(config.REPORTS / "chain_daily_forecast.csv")
    results["test"]["chain_daily_total"] = {name: metrics.all_measures(daily["sales"], daily[name]) for name in ["baseline_weekday_promo", "model"]}
    plots.actual_vs_forecast(daily.index, daily["sales"], daily["model"], "Total daily sales across all stores: forecast against actual (test period)", "Sales (millions of euros)", "05_chain_daily_forecast.png", scale=1e6)

    # Store by store
    store_error = metrics.per_store(test, "model")
    store_error_baseline = metrics.per_store(test, "baseline_weekday_promo")
    results["test"]["per_store_wape"] = {
        "median": round(float(store_error.median()), 4),
        "share_of_stores_under_10pct": round(float((store_error < 0.10).mean()), 4),
        "share_of_stores_over_20pct": round(float((store_error > 0.20).mean()), 4),
        "share_of_stores_where_model_beats_baseline": round(float((store_error < store_error_baseline).mean()), 4),
    }
    pd.DataFrame({"wape_model": store_error.round(4), "wape_baseline": store_error_baseline.round(4)}).sort_values("wape_model", ascending=False).to_csv(config.REPORTS / "error_by_store.csv")
    plots.store_error_histogram(store_error.to_numpy(), "06_error_by_store.png")
    typical = (store_error - store_error.median()).abs().idxmin()
    one = test[test["store"] == typical]
    results["test"]["example_store"] = {"store": int(typical), "wape": round(float(store_error[typical]), 4)}
    plots.actual_vs_forecast(one["date"], one["sales"], one["model"], f"A typical store (store {typical}): daily forecast against actual", "Daily sales (euros)", "07_example_store.png")

    # 4. What the model relies on: shuffle one feature at a time and see how much worse the forecast gets
    rng = np.random.default_rng(config.SEED)
    base_error = metrics.wape(test["sales"], test["model"])
    rows = []
    for column in features.FEATURES:
        shuffled = test.copy()
        shuffled[column] = rng.permutation(shuffled[column].to_numpy())
        rows.append({"feature": features.FEATURE_NAMES[column], "increase_in_error": metrics.wape(test["sales"], models.predict(model, shuffled)) - base_error})
    importance = pd.DataFrame(rows).sort_values("increase_in_error", ascending=False)
    importance.round(4).to_csv(config.REPORTS / "feature_importance.csv", index=False)
    plots.importance(importance, "08_feature_importance.png")

    with open(config.REPORTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps({k: results[k] for k in ["promotion", "test"]}, indent=2))
    print(by_week.to_string(index=False), by_type.to_string(index=False), by_promo.to_string(index=False), importance.round(4).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
