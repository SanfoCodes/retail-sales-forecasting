# Model card: store sales forecast

| | |
|---|---|
| **Purpose** | Forecast daily sales for each store, six weeks ahead, for staffing and stock planning |
| **Model** | Gradient boosted trees (scikit-learn HistGradientBoostingRegressor) on the log of sales |
| **Baselines** | (1) Store's weekday average over the last 8 weeks. (2) Store's weekday average with and without a promotion, over the last year |
| **Data** | Rossmann: 1,115 stores, 1 January 2013 to 31 July 2015, 844,338 open store-days |
| **Test** | The final six weeks, 20 June to 31 July 2015 (40,282 store-days, 281 million euros of sales), forecast using only data from before 20 June |
| **Backtest** | The same exercise from two earlier starting dates |
| **Inputs** | Calendar, planned promotions and holidays, opening pattern, store attributes, and four summaries of each store's past sales |
| **Not used** | Customer counts and any sales from inside the forecast period (not known in advance) |

## Performance

Error as a share of sales (WAPE):

| Six-week period starting | Weekday average | Weekday and promotion average | Model |
|---|---|---|---|
| 28 March 2015 | 20.8% | 11.8% | 9.5% |
| 9 May 2015 | 14.7% | 9.6% | 7.8% |
| 20 June 2015 (test) | 18.9% | 9.8% | 8.2% |

| Test period | Weekday and promotion average | Model |
|---|---|---|
| Store-day error (WAPE) | 9.8% | 8.2% |
| RMSPE | 0.138 | 0.118 |
| Bias (total forecast against total actual) | +0.1% | -0.1% |
| Daily total across all stores (WAPE) | 5.6% | 3.3% |

## Known weaknesses

- A handful of stores are forecast badly: 0.6% of stores have an error over 20%, and the worst two are near 50%. These need a person to look at them.
- The gain over a careful spreadsheet method is real but modest: 1.6 percentage points of store-day error.
- No weather, events, prices or stock data.
- Gives one number per store per day, with no range around it.
- The well-known competition results on this data (RMSPE near 0.10) are better. They use much heavier feature engineering and many models combined.

## Not for

Automatic ordering without review. The forecast has no measure of its own uncertainty.
