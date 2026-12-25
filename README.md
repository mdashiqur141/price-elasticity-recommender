# price-elasticity-recommender

Estimates how strongly the demand for each product responds to its price, using
ordinary sales transactions, and turns each estimate into a cautious pricing
suggestion: lower the price, raise it, or leave it alone. It is meant for
analysts at retailers and wholesalers who have invoice data but no pricing
experiments, and who want to know which products are worth a price test and in
which direction.

## Data

The repository includes a real data extract so that everything runs offline.

- **Source:** *Online Retail*, UCI Machine Learning Repository
  (https://doi.org/10.24432/C5BW33), licence CC BY 4.0. All invoice lines of a
  UK-based online gift-ware retailer from 2010-12-01 to 2011-12-09.
- **Extract:** `data/weekly_price_quantity.csv.gz`, 160,709 rows, one per
  product, week and unit price, with units sold and number of invoice lines;
  `data/products.csv` maps the 3,786 product codes to descriptions.
- **Cleaning:** cancellations, reversed sales, non-positive prices or
  quantities and non-product codes (postage, fees, manual adjustments) are
  removed; 524,621 of 541,909 invoice lines remain. Customer and invoice
  identifiers are not kept. Details and checksums are in
  [`data/SOURCE.md`](data/SOURCE.md).

## Method

1. **Weekly panel.** For each product and week: total units sold, and the
   median unit price over invoice lines (each line counts once, so one bulk
   order at a discount does not set the week's price). Weeks with less than
   half the volume of a median week (partial weeks at the start and end of the
   data) are dropped.
2. **Filters.** A product is estimated only if it has at least 20 weeks with
   sales, at least 3 distinct weekly prices, and a ratio of at least 1.10
   between the 90th and 10th percentile of its weekly price.
3. **Model.** Per product, ordinary least squares on
   `ln(quantity) = a + b·ln(price) + c·ln(market quantity)`. `b` is the own-price
   elasticity; the market quantity (all units the retailer sold that week)
   controls for season and overall demand. A 95% confidence interval for `b`
   comes from the classical standard error and the t distribution.
4. **Recommendation.** With constant elasticity, revenue rises with price when
   `b > -1` and falls when `b < -1`. A move is suggested only when the whole
   confidence interval is on one side of -1; the suggested price moves at most
   10% from the current price (median of the last four weeks) and never outside
   the product's observed range (5th to 95th percentile). Estimates that are
   positive, or more negative than -6, are treated as artefacts and get no
   recommendation. With `--unit-cost-share`, profit is maximised instead using
   `p* = cost·b/(1+b)`.
5. **Hold-out check.** The first 70% of each product's weeks are used for
   fitting, the last 30% for testing; the filters are applied to the fitting
   weeks only. The error measure is the mean absolute error of `ln(quantity)`,
   compared with (a) predicting the product's average and (b) the same model
   without price.

## Quick start

```
pip install -e .[dev]
python -m pytest -q
python -m elasticity summary
python -m elasticity evaluate
python -m elasticity recommend --top 10
python -m elasticity --out out recommend --unit-cost-share 0.5
```

To rebuild the extract from the original workbook (downloads about 23 MB):

```
pip install -e .[fetch]
python scripts/fetch_data.py
```

## Results on the real data

All figures are from runs of the commands above on the included extract
(December 2026).

**How many products can be estimated** (`summary`)

| Outcome | Products |
|---|---|
| Estimated | 1,157 |
| Too few weeks with sales | 1,558 |
| Fewer than 3 price levels | 676 |
| Too little price variation | 393 |
| Total | 3,784 |

So 31% of products qualify. Among them the elasticity quartiles are
-2.09 / -1.53 / -1.04; 97.3% of estimates are negative, 73.5% have a
confidence interval entirely below zero, and the median R² is 0.30.

**Hold-out check** (`evaluate`, 806 products with enough fitting and test weeks)

| Model | Median error, ln(quantity) |
|---|---|
| Product average (baseline) | 0.986 |
| Market index only | 0.967 |
| Price + market index | 0.887 |

The price model beats the product-average baseline for 59.2% of products and
the market-only model for 64.0%. Price adds information, but the improvement is
modest: a typical weekly prediction is still off by a factor of about
e^0.89 ≈ 2.4.

**Recommendations** (`recommend`, revenue objective, 10% maximum step)

| Action | Products |
|---|---|
| Hold | 931 |
| Lower | 174 |
| Raise | 15 |
| No recommendation (implausible estimate) | 37 |

Example rows from the top of the list (sorted by the least favourable revenue
change within the confidence interval):

| Product | Current | Suggested | Elasticity (95% CI) | Predicted revenue change |
|---|---|---|---|---|
| 21868 Potting Shed Tea Mug | 1.65 | 1.48 | -3.74 (-4.51, -2.96) | +33% (at least +23%) |
| 21933 Pink Vintage Paisley Picnic Bag | 2.05 | 1.85 | -3.55 (-4.37, -2.74) | +31% (at least +20%) |
| 21678 Paisley Pattern Stickers | 1.24 | 1.12 | -3.27 (-3.95, -2.59) | +27% (at least +18%) |

With a unit cost assumed at 50% of the current price (`--unit-cost-share 0.5`)
the split is 925 hold, 138 lower, 57 raise, 37 no recommendation.

## Limitations

- **Not a controlled experiment.** Prices in this data changed for reasons that
  also affect demand: clearance, promotions, and above all quantity discounts
  for wholesale buyers (a large order causes a low unit price, not only the
  other way round). This pushes estimates toward "more elastic" than the true
  response. The predicted revenue changes above are model outputs, not
  expected outcomes; they indicate which products to test, nothing more.
- **Most products cannot be estimated.** 69% fail the data filters, and for
  80% of those that pass, the tool says hold.
- **Weeks with zero sales are ignored**, because the model uses logarithms.
  Stock-outs and delistings are therefore invisible.
- **No cross-price effects**, no competitor prices, no promotion calendar and
  no cost data. The profit option uses a cost you assume.
- **One retailer, one year.** Results describe this data set only. Thresholds
  (20 weeks, 3 price levels, 1.10 ratio, 10% step, -6 cut-off) are defaults
  chosen by judgement, not tuned or validated elsewhere.
- **Classical standard errors** assume independent, equal-variance errors;
  weekly sales are autocorrelated, so the intervals are probably too narrow.

## Development note

The initial version of this project was written with AI assistance (Claude, Anthropic)
in December 2026. Review the code and results before relying on them.
