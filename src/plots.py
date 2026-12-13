"""Charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from . import config

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    }
)


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name)
    plt.close(fig)


def weekly_sales(weekly, name):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(weekly.index, weekly.to_numpy() / 1e6, color=BLUE, linewidth=1.8)
    ax.set_title("Weekly sales across all stores")
    ax.set_ylabel("Sales (millions of euros)")
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _save(fig, name)


def grouped_bars(labels, series, title, xlabel, ylabel, name, fmt="{:.1f}%", legend_loc="upper left"):
    """series: list of (label, values, colour)."""
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    top = max(max(values) for _, values, _ in series)
    for i, (label, values, colour) in enumerate(series):
        bars = ax.bar(x - 0.4 + width * (i + 0.5), values, width=width * 0.94, color=colour, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.015, fmt.format(value), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(loc=legend_loc, ncol=len(series))
    _save(fig, name)


def actual_vs_forecast(dates, actual, forecast, title, ylabel, name, scale=1.0):
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.plot(dates, np.asarray(actual) / scale, color=BLUE, linewidth=2, label="Actual")
    ax.plot(dates, np.asarray(forecast) / scale, color=ORANGE, linewidth=2, linestyle="--", label="Forecast")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(np.max(actual), np.max(forecast)) / scale * 1.22)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper left", ncol=2)
    _save(fig, name)


def store_error_histogram(errors, name):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.hist(np.clip(errors * 100, 0, 30), bins=30, color=BLUE)
    median = float(np.median(errors) * 100)
    ax.axvline(median, color=INK, linewidth=1, linestyle="--")
    ax.text(median + 0.4, ax.get_ylim()[1] * 0.92, f"Median store: {median:.1f}%", color=INK)
    ax.set_title("Forecast error by store (test period)")
    ax.set_xlabel("Error as a share of the store's sales (%), values over 30 shown at 30")
    ax.set_ylabel("Number of stores")
    _save(fig, name)


def importance(table, name):
    table = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.barh(table["feature"], table["increase_in_error"] * 100, color=BLUE, height=0.65)
    ax.set_title("What the model relies on")
    ax.set_xlabel("Increase in forecast error when the feature is shuffled (percentage points)")
    ax.grid(axis="y", visible=False)
    _save(fig, name)
