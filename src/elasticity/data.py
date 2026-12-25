"""Loading the extract and building the weekly product panel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "weekly_price_quantity.csv.gz"
DEFAULT_PRODUCTS = Path(__file__).resolve().parents[2] / "data" / "products.csv"

EXTRACT_COLUMNS = ["stock_code", "week_start", "unit_price", "quantity", "invoice_lines"]


def load_extract(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """Read the product x week x unit-price extract."""
    df = pd.read_csv(path, dtype={"stock_code": str})
    missing = set(EXTRACT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"extract is missing columns: {sorted(missing)}")
    df["week_start"] = pd.to_datetime(df["week_start"])
    return df[EXTRACT_COLUMNS]


def load_products(path: str | Path = DEFAULT_PRODUCTS) -> pd.Series:
    """Return a Series mapping stock_code -> description."""
    df = pd.read_csv(path, dtype=str)
    return df.set_index("stock_code")["description"]


def weekly_panel(extract: pd.DataFrame) -> pd.DataFrame:
    """Collapse the extract to one row per product and week.

    quantity : total units sold in the week
    price    : median unit price over invoice lines (each line counts once).
               A line-weighted median tracks the price most orders paid and is
               less sensitive to a single bulk order at a discount than a
               quantity-weighted mean would be.
    """
    df = extract.sort_values(["stock_code", "week_start", "unit_price"]).reset_index(drop=True)
    grp = df.groupby(["stock_code", "week_start"], sort=False)
    cum = grp["invoice_lines"].cumsum()
    total = grp["invoice_lines"].transform("sum")
    # first price level at which half of the week's lines are covered
    at_median = df[cum * 2 >= total].groupby(["stock_code", "week_start"], sort=False).head(1)
    price = at_median.set_index(["stock_code", "week_start"])["unit_price"]
    out = grp.agg(quantity=("quantity", "sum"), invoice_lines=("invoice_lines", "sum"))
    out["price"] = price
    return out.reset_index()


def market_index(panel: pd.DataFrame) -> pd.Series:
    """Total units sold per week across all products (a demand-level control)."""
    return panel.groupby("week_start")["quantity"].sum().rename("market_quantity")


def drop_partial_weeks(panel: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Drop weeks whose total volume is far below a normal week.

    The first and last calendar weeks of the data, and the Christmas shutdown,
    cover only a few trading days. Weeks with market volume below `min_share`
    of the median week are removed so they do not act as artificial low-demand
    observations.
    """
    market = market_index(panel)
    keep = market[market >= min_share * float(np.median(market))].index
    return panel[panel["week_start"].isin(keep)].reset_index(drop=True)
