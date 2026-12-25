"""Rebuild the data extract from the original UCI "Online Retail" workbook.

Usage:
    python scripts/fetch_data.py                 # download, clean, write data/
    python scripts/fetch_data.py --xlsx PATH     # reuse an already downloaded workbook

The original workbook (about 23 MB, 541,909 invoice lines) is not stored in this
repository. This script downloads it from the UCI Machine Learning Repository,
applies the cleaning rules below and writes two small files:

    data/weekly_price_quantity.csv.gz   one row per product x week x unit price
    data/products.csv                   product code -> most common description

Cleaning rules (counts are printed when the script runs):
  1. drop cancellation lines (InvoiceNo starting with "C");
  2. drop sale lines that were later reversed by a cancellation of the same
     customer, product and quantity (one sale line per cancellation line);
  3. drop lines with non-positive quantity or non-positive unit price;
  4. keep only product codes of the form 5 digits + optional letters
     (removes POST, DOT, M, BANK CHARGES, AMAZONFEE, gift vouchers, ...).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ROOT = Path(__file__).resolve().parents[1]
PRODUCT_CODE = r"^\d{5}[A-Z]*$"


def download_workbook() -> bytes:
    """Download the zip from UCI and return the bytes of the xlsx inside it."""
    resp = requests.get(URL, headers={"User-Agent": "data-fetch/1.0"}, timeout=300)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        return zf.read("Online Retail.xlsx")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the cleaning rules; return clean invoice lines and a count log."""
    log: dict[str, int] = {"raw_lines": len(raw)}
    df = raw.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()

    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancels = df[is_cancel & df["CustomerID"].notna()].copy()
    sales = df[~is_cancel].copy()
    log["cancellation_lines"] = int(is_cancel.sum())

    # Rule 2: match each cancellation line to one sale line with the same
    # customer, product and quantity, and remove that sale line as well.
    cancels["qty_abs"] = -cancels["Quantity"]
    key = ["CustomerID", "StockCode", "qty_abs"]
    cancels["rank"] = cancels.groupby(key).cumcount()
    sales["qty_abs"] = sales["Quantity"]
    sales["rank"] = sales.groupby(key, dropna=False).cumcount()
    marked = sales.merge(
        cancels[key + ["rank"]].assign(reversed_=True), on=key + ["rank"], how="left"
    )
    reversed_mask = marked["reversed_"].eq(True).to_numpy()
    log["reversed_sale_lines"] = int(reversed_mask.sum())
    sales = sales[~reversed_mask]

    positive = (sales["Quantity"] > 0) & (sales["UnitPrice"] > 0)
    log["non_positive_lines"] = int((~positive).sum())
    sales = sales[positive]

    is_product = sales["StockCode"].str.match(PRODUCT_CODE)
    log["non_product_lines"] = int((~is_product).sum())
    sales = sales[is_product]
    log["clean_lines"] = len(sales)
    return sales.drop(columns=["qty_abs", "rank"]), log


def build_extract(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate clean lines to product x week x unit price."""
    s = sales.copy()
    day = pd.to_datetime(s["InvoiceDate"]).dt.normalize()
    s["week_start"] = (day - pd.to_timedelta(day.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
    s["unit_price"] = s["UnitPrice"].round(2)
    s = s[s["unit_price"] > 0]
    weekly = (
        s.groupby(["StockCode", "week_start", "unit_price"], as_index=False)
        .agg(quantity=("Quantity", "sum"), invoice_lines=("Quantity", "size"))
        .rename(columns={"StockCode": "stock_code"})
        .sort_values(["stock_code", "week_start", "unit_price"])
    )
    desc = s.dropna(subset=["Description"]).copy()
    desc["Description"] = desc["Description"].astype(str).str.strip()
    products = (
        desc.groupby("StockCode")["Description"]
        .agg(lambda x: x.value_counts().index[0])
        .rename("description")
        .reset_index()
        .rename(columns={"StockCode": "stock_code"})
        .sort_values("stock_code")
    )
    return weekly, products


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xlsx", type=Path, help="path to an already downloaded 'Online Retail.xlsx'")
    args = ap.parse_args()

    source = args.xlsx.read_bytes() if args.xlsx else download_workbook()
    raw = pd.read_excel(io.BytesIO(source))
    sales, log = clean(raw)
    weekly, products = build_extract(sales)

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    weekly_path = out / "weekly_price_quantity.csv.gz"
    products_path = out / "products.csv"
    # mtime=0 keeps the gzip bytes (and the SHA-256) reproducible.
    weekly.to_csv(weekly_path, index=False, compression={"method": "gzip", "mtime": 0})
    products.to_csv(products_path, index=False, lineterminator="\n")

    for k, v in log.items():
        print(f"{k:22s} {v:>9,d}")
    print(f"weekly rows            {len(weekly):>9,d}")
    print(f"products               {len(products):>9,d}")
    print(f"weeks                  {weekly['week_start'].nunique():>9,d}")
    for p in (weekly_path, products_path):
        print(f"{p.name}  {p.stat().st_size:,d} bytes  sha256={sha256(p)}")


if __name__ == "__main__":
    main()
