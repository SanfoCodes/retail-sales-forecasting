# Retail Sales Forecasting

A six-week-ahead forecast of daily sales for 1,115 stores, tested the way a forecast is actually used: made on one day, using only what is known that day, and judged against what happened next.

Demand forecasting is one of the most common jobs for a data scientist in retail and e-commerce. Staffing rotas, stock orders and promotion plans all start from it. This project uses real sales data from the Rossmann drugstore chain and covers the parts that matter in practice: a strong baseline to beat, features that would really be available in advance, a backtest over several periods, and error measured in terms a store manager would recognise.

## Contents

1. [The business problem](#the-business-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Data](#data)
4. [Approach](#approach)
5. [Results in detail](#results-in-detail)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)

## The business problem

A store manager writes the staff rota weeks in advance. Too many staff on a quiet day is wasted wages; too few on a busy day means queues and lost sales. The same is true of stock. Both decisions need an answer to one question: **how much will this store sell on each day over the next six weeks?**

Rossmann asked exactly this of its store managers, who each produced their own forecast with varying accuracy. A single, consistent model for all stores is the alternative.

Forecasting has traps that ordinary prediction tasks do not:

| Trap | What goes wrong | How it is handled here |
|---|---|---|
| Using information from the future | The model looks excellent in testing and fails in use | Every input is checked: would it be known six weeks ahead? |
| Testing on a random sample of days | The model is tested on days surrounded by days it trained on | Test on a block of time after the training data |
| Trusting one test period | One period may be unusually easy or hard | Backtest: repeat the forecast from three starting dates |
| No baseline | Any model looks good compared with nothing | Two baselines, including one a careful planner could build in a spreadsheet |

**The question for this project:** standing on 19 June 2015, forecast every store's daily sales from 20 June to 31 July, and show whether a model does better than simple averages.

## Results at a glance

Test period: **20 June to 31 July 2015**, all 1,115 stores, 40,282 open store-days and 281 million euros of sales. Nothing from this period was used to build the forecast.

Error is given as a share of sales: "off by 8%" means the misses, added up, come to 8% of what was sold.

| | Weekday average (simple baseline) | Weekday and promotion average (strong baseline) | Model |
|---|---|---|---|
| Error per store per day | 18.9% | 9.8% | **8.2%** |
| Error on the daily total for all stores | | 5.6% | **3.3%** |

- **The model forecasts store-level daily sales to within 8.2%**, and the chain's total daily sales to within 3.3%.
- **It beats the strong baseline in 88% of stores**, cutting store-day error by about a sixth and error on the chain total by about 40%.
- **Most of the gain over the simple baseline comes from one thing: knowing when promotions run.** Adding promotions to a simple average halves the error (18.9% to 9.8%). The model's extra gain on top is smaller (9.8% to 8.2%).
- **The result holds up over time.** In three separate six-week periods the model's error was 9.5%, 7.8% and 8.2%, and it beat both baselines each time.
- **The forecast is not biased**: total forecast sales are within 0.1% of actual.
- **83% of stores have an error under 10%.** A few stores are forecast badly, with errors up to 49%, and need individual attention.

## Data

Real daily sales for **1,115 Rossmann stores in Germany, from 1 January 2013 to 31 July 2015**: about a million rows, 5.9 billion euros of sales. Rossmann released the data for a Kaggle competition. The pipeline downloads it on first run. The column guide is in [`data/README.md`](data/README.md).

![Weekly sales](reports/figures/01_weekly_sales.png)

Sales are steady from year to year, with a sharp peak before Christmas and a regular two-week rhythm. That rhythm is promotions. The dip in the second half of 2014 is not a fall in demand: 180 stores have no data for those six months.

![Promotions by weekday](reports/figures/02_promotion_by_weekday.png)

Promotions run Monday to Friday, in alternating blocks. Two things stand out:

- A promotion raises average sales on every weekday.
- **The effect fades through the week**: sales on a promotion Monday are 57% higher than on an ordinary Monday, but by Friday the gap is 22%. Customers respond to the start of a promotion.

A model that knows only "promotion: yes or no" misses this. One that can combine promotion with day of the week picks it up.

## Approach

### 1. What is forecast

Daily sales for each store on each day it is open. Closed days (17% of store-days, mostly Sundays and public holidays) are planned in advance and have zero sales, so they need no forecast.

### 2. Only what is known six weeks ahead

Every input was checked against one question: on the day the forecast is made, would we know this?

| Used | Not used |
|---|---|
| The calendar: weekday, day of month, month, week, year | **Customer numbers.** They are in the data and predict sales almost perfectly, but they are only known after the day is over. |
| Planned promotions, public and school holidays | **Recent sales inside the forecast period**, such as "yesterday's sales". Six weeks ahead, yesterday has not happened yet. |
| Whether the store is closed the day before or after | |
| Store type, product range, distance to nearest competitor | |
| Summaries of the store's own past sales | |

The second exclusion is the one most often got wrong. Lagged sales are the strongest features in short-range forecasting, and it is easy to build them and test on data where they are filled in. In real use, most of them would be blank.

### 3. Store summaries built from the past only

Stores differ far more from each other than days do: the largest sells many times what the smallest does. Four summaries carry each store's level into the model:

- its average daily sales,
- its average for each day of the week,
- its usual uplift from promotions,
- its average over the most recent 8 weeks (to pick up a store that is growing or declining).

These are calculated **only from days before the forecast starts**, and recalculated for each backtest period. A test changes the future data and confirms the summaries do not move.

### 4. Two baselines

- **Weekday average:** the store's average for that weekday over the last 8 weeks.
- **Weekday and promotion average:** the store's average for that weekday, separately for promotion and non-promotion days, over the last year. This is what a careful planner could build in a spreadsheet, and it is the real benchmark.

### 5. The model

Gradient boosted trees (scikit-learn's `HistGradientBoostingRegressor`), one model for all stores, trained on the **log of sales**. Working in logs means the model learns percentage effects ("a promotion adds 20%"), which suit a mix of large and small stores better than euro amounts.

### 6. Backtesting

The forecast is made three times, from three starting dates, each time using only data from before that date:

| Forecast period | Training data ends |
|---|---|
| 28 March to 8 May 2015 | 27 March |
| 9 May to 19 June 2015 | 8 May |
| **20 June to 31 July 2015 (final test)** | 19 June |

### 7. Measures

- **Error as a share of sales (WAPE):** the sum of the absolute misses divided by total sales. The main measure, because it reads in business terms.
- **Bias:** total forecast against total actual. A forecast can have small errors and still lean high or low, which matters for stock.
- **RMSPE:** the measure used in the original competition, reported for comparison.

## Results in detail

### Backtest

![Backtest](reports/figures/03_backtest.png)

| Six-week period starting | Weekday average | Weekday and promotion average | Model |
|---|---|---|---|
| 28 March 2015 | 20.8% | 11.8% | **9.5%** |
| 9 May 2015 | 14.7% | 9.6% | **7.8%** |
| 20 June 2015 (test) | 18.9% | 9.8% | **8.2%** |

The order is the same every time, and the model's margin over the strong baseline is steady at 1.6 to 2.3 percentage points. The first period is hardest for every method: it includes Easter.

The largest single improvement in the table is from the first column to the second. Simply splitting the average by promotion roughly halves the error. That is worth saying plainly: **a well-chosen simple method captures most of the value**, and the model's contribution is the last step, not the first.

### Bias

| Test period | Weekday average | Weekday and promotion average | Model |
|---|---|---|---|
| Total forecast against total actual | +8.1% | +0.1% | -0.1% |

The simple baseline over-forecasts by 8%, because the 8 weeks before the test period happened to contain more promotion days. In the two backtest periods the model leaned 1.5% and 2.1% low, so a small under-forecast is something to watch.

### How far ahead

![Error by week ahead](reports/figures/04_error_by_week_ahead.png)

Error does not grow with distance: week 6 (8.3%) is no worse than week 2 (9.6%). This is a direct result of the design. The model uses nothing that goes stale, so a forecast for day 42 is as well informed as one for day 1. The differences between weeks come from which weeks had promotions and the start of school holidays.

### The chain as a whole

![Chain daily forecast](reports/figures/05_chain_daily_forecast.png)

Added up across all stores, the forecast follows the daily total closely: 3.3% error, against 5.6% for the strong baseline. Errors at individual stores partly cancel out. The promotion weeks, the fading effect within each, and the near-zero Sundays are all reproduced. The largest misses are on 30 June and 1 July, in the middle of a promotion week: the forecast was 8% low on the first day and 13% high on the second.

### Store by store

![Error by store](reports/figures/06_error_by_store.png)

| Stores with error | Share of stores |
|---|---|
| Under 10% | 83% |
| Over 20% | 0.6% |

The median store has an error of 7.8%. The worst few are listed in [`reports/error_by_store.csv`](reports/error_by_store.csv); the two worst are near 49% and 46%, and the baseline is just as wrong on them. Something changed at those stores that the past does not explain, such as a refit or a new competitor. A forecast system should flag such stores for a person to review, not hide them in an average.

![Example store](reports/figures/07_example_store.png)

A typical store, at the median error. The forecast gets the weekly shape and the promotion weeks right, and runs somewhat low for this store through mid-July.

By store type the model's error is similar throughout (7.1% to 8.4%), and it is about the same on promotion days (8.3%) as on other days (8.1%).

### What the model relies on

![Feature importance](reports/figures/08_feature_importance.png)

The store's own average for that weekday matters most by a wide margin, then whether a promotion is running, then the store's recent level. Whether the store was closed the day before also matters. Public holidays show no importance only because stores are closed on them, so they hardly appear among open days.

## Limitations

- **A modest gain over a good baseline.** The model cuts store-day error from 9.8% to 8.2%. Whether that justifies running a model depends on what a percentage point of forecast error costs the business, which this project does not measure.
- **No range around the forecast.** A planner needs to know not only the expected sales but how wrong it might be. A next version should give a low and high estimate.
- **Missing drivers:** weather, local events, prices, and what was on promotion.
- **A few stores are badly forecast** and the model gives no warning of which.
- **Not the best possible score.** The top competition entries reached an RMSPE near 0.10, against 0.118 here, using far more feature engineering, outside data such as weather, and many models combined. This project aims for a method that is simple to explain and safe from leakage.
- **The store summaries are slightly optimistic in training**, because a store's average includes the day being predicted. With several hundred days per store the effect is small, and it does not touch the test period.
- **New stores** with no history cannot be forecast this way.
- **One chain, 2013 to 2015.** The method carries over; the numbers do not.

## How to run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/SanfoCodes/retail-sales-forecasting.git
cd retail-sales-forecasting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # downloads about 38 MB on first run, then takes a minute or two
python -m pytest -q              # 8 tests
```

The pipeline rewrites everything under `reports/`.

## Repository layout

```
retail-sales-forecasting/
├── run_pipeline.py            Runs everything, start to finish
├── src/
│   ├── config.py              Paths, forecast horizon, backtest dates
│   ├── data.py                Download, join stores to sales, cut a forecast window
│   ├── features.py            Calendar features and store summaries built from the past only
│   ├── models.py              Two baselines and the gradient boosted model
│   ├── metrics.py             WAPE, RMSPE, bias, error by group and by store
│   └── plots.py               All figures
├── tests/test_project.py      Checks on windows, leakage, baselines and metrics
├── data/README.md             Source, column guide, things to know
└── reports/
    ├── metrics.json           Every number quoted in this README
    ├── backtest.csv
    ├── chain_daily_forecast.csv
    ├── error_by_store.csv
    ├── error_by_week_ahead.csv
    ├── error_by_store_type.csv
    ├── error_by_promotion.csv
    ├── feature_importance.csv
    ├── MODEL_CARD.md
    └── figures/
```

## What I would do next

1. **Forecast a range, not a point**, using quantile loss, so planners can staff for a busy day and not only an average one.
2. **Flag stores whose recent sales have left their usual pattern**, for manual review.
3. **Add weather and local events.**
4. **Compare with a classical time-series method** (such as exponential smoothing per store) as a third baseline.
5. **Put a cost on error**: translate a percentage point of forecast error into staff hours or stock, to decide how much accuracy is worth paying for.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, pytest.
