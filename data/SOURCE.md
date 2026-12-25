# Data source

| | |
|---|---|
| Dataset | Online Retail |
| Publisher | UCI Machine Learning Repository (donated by Daqing Chen, London South Bank University) |
| Landing page | https://archive.ics.uci.edu/dataset/352/online+retail |
| Download URL | https://archive.ics.uci.edu/static/public/352/online+retail.zip |
| DOI | https://doi.org/10.24432/C5BW33 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Retrieved | 2026-12-25 |
| Content | All invoice lines of a UK-based online gift-ware retailer, 2010-12-01 to 2011-12-09 (541,909 lines) |

Citation: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5BW33

## What is stored here

The original workbook is not stored in this repository. The two files below are
a derived, aggregated extract produced by `scripts/fetch_data.py` (changes from
the original: cleaning, aggregation to weeks, removal of customer and invoice
identifiers and of the country column).

| File | Rows | SHA-256 |
|---|---|---|
| `weekly_price_quantity.csv.gz` | 160,709 | `e175d77000168bb67e93a068659c3eef114947ce1d50ca48929b61d4672c6384` |
| `products.csv` | 3,786 | `aad40a669476364afc31964e9166020098d75d25f1a3aa30eae6a30d745c91b6` |

`weekly_price_quantity.csv.gz`: one row per product (`stock_code`), week
(`week_start`, the Monday of the week) and `unit_price` (GBP, rounded to the
penny), with `quantity` (units sold) and `invoice_lines` (number of invoice
lines at that price in that week).

`products.csv`: `stock_code` and the description most often used for it.

## Cleaning applied (line counts from the run on 2026-12-25)

| Step | Lines |
|---|---|
| Lines in the original workbook | 541,909 |
| Removed: cancellation lines (InvoiceNo starts with "C") | 9,288 |
| Removed: sale lines reversed by a cancellation of the same customer, product and quantity | 3,188 |
| Removed: non-positive quantity or unit price | 2,516 |
| Removed: non-product codes (not 5 digits + optional letters, e.g. POST, DOT, M) | 2,296 |
| Lines kept | 524,621 |

The rules are applied in this order, each to the lines that remain:
541,909 - 9,288 - 3,188 - 2,516 - 2,296 = 524,621.
