"""Per-product constant-elasticity demand model and its out-of-sample check.

Model for one product, one observation per week with sales:

    ln(quantity_t) = a + b * ln(price_t) + c * ln(market_quantity_t) + e_t

`b` is the own-price elasticity. `market_quantity_t` is the total number of
units the retailer sold that week across all products; it absorbs seasonality
and overall demand level so they are not attributed to price.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Filters:
    """Minimum data requirements before an elasticity is estimated."""

    min_weeks: int = 20
    min_price_levels: int = 3
    min_price_ratio: float = 1.10  # 90th / 10th percentile of weekly price


@dataclass(frozen=True)
class OLSResult:
    coef: np.ndarray
    se: np.ndarray
    dof: int
    r2: float


def ols(X: np.ndarray, y: np.ndarray) -> OLSResult:
    """Ordinary least squares with classical standard errors.

    X must already contain the intercept column.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    if n <= k:
        raise ValueError("need more observations than coefficients")
    xtx_inv = np.linalg.pinv(X.T @ X)
    coef = xtx_inv @ X.T @ y
    resid = y - X @ coef
    dof = n - k
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(np.clip(np.diag(xtx_inv) * sigma2, 0.0, None))
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else 0.0
    return OLSResult(coef=coef, se=se, dof=dof, r2=r2)


def qualifies(prices: np.ndarray, filters: Filters) -> tuple[bool, str]:
    """Check whether a product's weekly price series can support an estimate."""
    prices = np.asarray(prices, dtype=float)
    if len(prices) < filters.min_weeks:
        return False, "too_few_weeks"
    if len(np.unique(prices)) < filters.min_price_levels:
        return False, "too_few_price_levels"
    lo, hi = np.quantile(prices, [0.10, 0.90])
    if hi / lo < filters.min_price_ratio:
        return False, "too_little_price_variation"
    return True, "ok"


@dataclass(frozen=True)
class ElasticityFit:
    stock_code: str
    n_weeks: int
    n_price_levels: int
    price_low: float   # 5th percentile of weekly price
    price_high: float  # 95th percentile of weekly price
    current_price: float  # median price of the last 4 weeks with sales
    elasticity: float
    std_error: float
    ci_low: float
    ci_high: float
    market_coef: float
    intercept: float
    r2: float


def _design(prices: np.ndarray, market: np.ndarray, use_price: bool = True) -> np.ndarray:
    cols = [np.ones(len(prices))]
    if use_price:
        cols.append(np.log(prices))
    cols.append(np.log(market))
    return np.column_stack(cols)


def fit_product(product: pd.DataFrame, level: float = 0.95) -> ElasticityFit:
    """Fit the model for one product.

    `product` needs columns week_start, quantity, price, market_quantity and
    one row per week with sales.
    """
    p = product.sort_values("week_start")
    prices = p["price"].to_numpy(float)
    res = ols(_design(prices, p["market_quantity"].to_numpy(float)), np.log(p["quantity"].to_numpy(float)))
    b, se = float(res.coef[1]), float(res.se[1])
    t_crit = float(stats.t.ppf(0.5 + level / 2.0, res.dof))
    return ElasticityFit(
        stock_code=str(p["stock_code"].iloc[0]),
        n_weeks=len(p),
        n_price_levels=int(len(np.unique(prices))),
        price_low=float(np.quantile(prices, 0.05)),
        price_high=float(np.quantile(prices, 0.95)),
        current_price=float(np.median(prices[-4:])),
        elasticity=b,
        std_error=se,
        ci_low=b - t_crit * se,
        ci_high=b + t_crit * se,
        market_coef=float(res.coef[2]),
        intercept=float(res.coef[0]),
        r2=res.r2,
    )


def attach_market(panel: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Add the market_quantity column to the weekly panel."""
    return panel.merge(market.reset_index(), on="week_start", how="left")


def fit_all(panel: pd.DataFrame, filters: Filters = Filters()) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fit every qualifying product.

    Returns a DataFrame of fits (one row per qualifying product) and a count of
    products by qualification outcome.
    """
    fits: list[dict] = []
    outcome: dict[str, int] = {}
    for _, product in panel.groupby("stock_code", sort=True):
        ok, reason = qualifies(product["price"].to_numpy(), filters)
        outcome[reason] = outcome.get(reason, 0) + 1
        if ok:
            fits.append(asdict(fit_product(product)))
    return pd.DataFrame(fits), outcome


def evaluate_out_of_sample(
    panel: pd.DataFrame,
    filters: Filters = Filters(),
    train_share: float = 0.7,
    min_test_weeks: int = 6,
) -> pd.DataFrame:
    """Time-ordered hold-out check for each product.

    The first `train_share` of a product's weeks are used for fitting, the rest
    for testing. The filters are applied to the training weeks only, so the
    test weeks play no part in selecting products. Errors are mean absolute
    errors of ln(quantity):

      mae_baseline : predict the training average of ln(quantity) every week
      mae_market   : model with the market index but without price
      mae_price    : full model (price + market index)

    The market index of a test week is taken as known; the comparison of
    mae_price with mae_market isolates what price adds.
    """
    rows: list[dict] = []
    for code, product in panel.groupby("stock_code", sort=True):
        p = product.sort_values("week_start")
        n_train = int(np.floor(len(p) * train_share))
        train, test = p.iloc[:n_train], p.iloc[n_train:]
        if len(test) < min_test_weeks:
            continue
        ok, _ = qualifies(train["price"].to_numpy(), filters)
        if not ok:
            continue
        y_tr = np.log(train["quantity"].to_numpy(float))
        y_te = np.log(test["quantity"].to_numpy(float))
        pr_tr, mk_tr = train["price"].to_numpy(float), train["market_quantity"].to_numpy(float)
        pr_te, mk_te = test["price"].to_numpy(float), test["market_quantity"].to_numpy(float)
        full = ols(_design(pr_tr, mk_tr), y_tr)
        market_only = ols(_design(pr_tr, mk_tr, use_price=False), y_tr)
        rows.append(
            {
                "stock_code": code,
                "n_train": len(train),
                "n_test": len(test),
                "elasticity_train": float(full.coef[1]),
                "mae_baseline": float(np.mean(np.abs(y_te - y_tr.mean()))),
                "mae_market": float(np.mean(np.abs(y_te - _design(pr_te, mk_te, False) @ market_only.coef))),
                "mae_price": float(np.mean(np.abs(y_te - _design(pr_te, mk_te) @ full.coef))),
            }
        )
    return pd.DataFrame(rows)


def summarise_evaluation(ev: pd.DataFrame) -> dict[str, float]:
    """Aggregate the per-product hold-out errors."""
    if ev.empty:
        return {"products": 0}
    return {
        "products": int(len(ev)),
        "median_mae_baseline": float(ev["mae_baseline"].median()),
        "median_mae_market": float(ev["mae_market"].median()),
        "median_mae_price": float(ev["mae_price"].median()),
        "share_price_beats_baseline": float((ev["mae_price"] < ev["mae_baseline"]).mean()),
        "share_price_beats_market": float((ev["mae_price"] < ev["mae_market"]).mean()),
    }
