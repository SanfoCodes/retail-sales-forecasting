"""Settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# A public copy of the Kaggle files (see data/README.md for the original).
SOURCE = "https://media.githubusercontent.com/media/tiepvupsu/tabml_data/master/rossmann/"
FILES = ["train.csv", "store.csv"]

SEED = 42

# The business asks for a forecast six weeks ahead.
HORIZON_DAYS = 42

# Each "origin" is the first day of a six-week period to forecast, using only data from before it.
# The last one is the final test. The earlier ones are a backtest: the same exercise repeated in the past.
TEST_ORIGIN = "2015-06-20"
BACKTEST_ORIGINS = ["2015-03-28", "2015-05-09"]

# How far back the store summaries and the simple baselines look.
RECENT_WEEKS = 8
