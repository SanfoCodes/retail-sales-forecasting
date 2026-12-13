# Data

## Source

**Rossmann Store Sales**, released by the German drugstore chain Rossmann for a Kaggle competition in 2015.

- Original: https://www.kaggle.com/competitions/rossmann-store-sales

It contains real daily sales for **1,115 Rossmann stores from 1 January 2013 to 31 July 2015**, with a second file describing each store.

The files are **not stored in this repository** (about 38 MB). `python run_pipeline.py` downloads them into `data/raw/` on first run from a public GitHub copy of the Kaggle files (the address is in `src/config.py`). If that copy is ever unavailable, download `train.csv` and `store.csv` from the Kaggle page and place them in `data/raw/`.

The copy matches the published facts about the original: 1,017,209 rows in `train.csv`, 1,115 stores, dates from 2013-01-01 to 2015-07-31.

## `train.csv`: one row per store per day

| Column | Meaning | Known six weeks ahead? |
|---|---|---|
| `Store` | Store number | Yes |
| `Date`, `DayOfWeek` | The day | Yes |
| `Sales` | Turnover that day, in euros. **This is what is forecast.** | No |
| `Customers` | Number of customers that day | **No. Not used.** |
| `Open` | 1 if the store was open | Yes (opening days are planned) |
| `Promo` | 1 if a promotion was running in the store | Yes (promotions are planned) |
| `StateHoliday` | Public holiday (a, b, c) or 0. Reduced to yes/no. | Yes |
| `SchoolHoliday` | 1 if schools were closed | Yes |

## `store.csv`: one row per store

| Column | Meaning | Used |
|---|---|---|
| `StoreType` | Four store formats, a to d | Yes |
| `Assortment` | Range of products: a (basic), b (extra), c (extended) | Yes |
| `CompetitionDistance` | Metres to the nearest competitor | Yes |
| `CompetitionOpenSince...` | When that competitor opened. Missing for a third of stores. | No |
| `Promo2` | 1 if the store takes part in a long-running coupon scheme | Yes |
| `Promo2Since...`, `PromoInterval` | Details of that scheme | No |

## Things to know about the data

- **Stores are closed on 17% of store-days**, mostly Sundays (only about 2.5% of store-Sundays are open) and public holidays. Closed days have zero sales and are known in advance, so they are not forecast.
- **54 open days have zero sales.** They are left out, because a percentage error cannot be calculated on zero.
- **180 stores have no rows from 1 July to 31 December 2014.** The model does not use features that need an unbroken daily history, so these stores are handled like the rest.
- **Promotions only run Monday to Friday.**
- **What is missing:** weather, local events, prices, stock levels, and what was on promotion.
