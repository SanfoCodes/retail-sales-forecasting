"""Small checks on the building blocks. They use made-up data, so they run without the download."""
import numpy as np
import pandas as pd
import pytest

from src import config, data, features, metrics, models


@pytest.fixture
def sales():
    """Two stores, 200 days. Store 2 sells twice as much; promotions add 50%; Sundays are closed."""
    rng = np.random.default_rng(0)
    rows = []
    for store, level in [(1, 1000.0), (2, 2000.0)]:
        for date in pd.date_range("2015-01-01", periods=200):
            is_open = int(date.dayofweek != 6)
            promo = int(date.dayofweek < 5 and date.isocalendar().week % 2 == 0)
            value = level * (1.5 if promo else 1.0) * rng.normal(1.0, 0.02) * is_open
            rows.append({"store": store, "date": date, "sales": round(value), "customers": round(value / 10), "open": is_open, "promo": promo,
                         "state_holiday": 0, "school_holiday": 0, "store_type": "a", "assortment": "a", "competition_distance": 500.0, "promo2": 0})
    return features.add_calendar(pd.DataFrame(rows))


def test_window_never_overlaps_and_is_six_weeks(sales):
    past, future = data.window(sales, "2015-06-01")
    assert past["date"].max() < pd.Timestamp("2015-06-01") <= future["date"].min()
    assert future["date"].nunique() == config.HORIZON_DAYS


def test_trading_days_exclude_closed_days(sales):
    assert (data.trading(sales)["day_of_week"] != 6).all()


def test_customers_is_not_a_model_input():
    assert "customers" not in features.FEATURES and "sales" not in features.FEATURES


def test_closed_neighbour_flags(sales):
    one = sales[sales["store"] == 1].set_index("date")
    assert one.loc["2015-01-05", "closed_yesterday"] == 1    # Monday after a closed Sunday
    assert one.loc["2015-01-03", "closed_tomorrow"] == 1     # Saturday before a closed Sunday
    assert one.loc["2015-01-07", "closed_yesterday"] == 0


def test_store_history_uses_only_the_past(sales):
    past, future = data.window(sales, "2015-06-01")
    history = features.store_history(past)
    changed = sales.copy()
    changed.loc[changed["date"] >= "2015-06-01", "sales"] *= 10      # change the future
    history_after = features.store_history(data.window(changed, "2015-06-01")[0])
    for name in history:
        pd.testing.assert_series_equal(history[name], history_after[name])
    assert history["store_average"][2] == pytest.approx(2 * history["store_average"][1], rel=0.05)
    assert history["store_promo_lift"][1] == pytest.approx(1.5, rel=0.05)


def test_baselines_recover_the_pattern(sales):
    past, future = data.window(sales, "2015-06-01")
    past, future = data.trading(past), data.trading(future)
    simple = models.baseline_weekday(past, future)
    with_promo = models.baseline_weekday_promo(past, future)
    assert len(simple) == len(with_promo) == len(future)
    assert metrics.wape(future["sales"], with_promo) < 0.05
    assert metrics.wape(future["sales"], with_promo) < metrics.wape(future["sales"], simple)


def test_model_learns_the_pattern(sales):
    past, future = data.window(sales, "2015-06-01")
    history = features.store_history(past)
    train = features.add_history(data.trading(past), history)
    future = features.add_history(data.trading(future), history)
    forecast = models.predict(models.fit_boosting(train), future)
    assert (forecast > 0).all()
    assert metrics.wape(future["sales"], forecast) < 0.10


def test_error_measures_on_a_hand_example():
    actual, forecast = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert metrics.wape(actual, forecast) == pytest.approx(30 / 300)
    assert metrics.bias(actual, forecast) == pytest.approx(290 / 300 - 1)
    assert metrics.rmspe(actual, forecast) == pytest.approx(0.1)
