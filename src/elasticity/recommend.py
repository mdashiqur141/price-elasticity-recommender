"""Turn an elasticity estimate into a price recommendation.

With constant elasticity b, quantity is q(p) = A * p**b and revenue is
R(p) = A * p**(1 + b). Revenue therefore rises with price when b > -1
(inelastic demand) and falls with price when b < -1 (elastic demand), so the
revenue-maximising price inside an allowed range is always one of its ends.
The range used here is the product's own observed price range (5th to 95th
percentile of weekly prices); the model is never extrapolated beyond it.

A recommendation is made only when the confidence interval of b lies entirely
on one side of -1 and the point estimate is negative. Otherwise the answer is
"hold" or "no_recommendation".

The recommended price is a test step, not a jump to the end of the range: it
moves at most `max_step` (default 10%) from the current price. Observational
estimates are too uncertain to justify larger moves without a trial.

If a unit cost is supplied, profit (p - cost) * q(p) is maximised instead. For
b < -1 the unconstrained optimum is p* = cost * b / (1 + b), which is then
clipped to the observed range.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RAISE, LOWER, HOLD, IMPLAUSIBLE = "raise", "lower", "hold", "no_recommendation"

# Estimates more extreme than this are treated as artefacts (clearance sales,
# bulk price tiers) rather than as a demand response worth acting on.
MAX_PLAUSIBLE_MAGNITUDE = 6.0


@dataclass(frozen=True)
class Recommendation:
    action: str
    recommended_price: float
    reason: str
    revenue_change_pct: float       # at the point estimate, vs current price
    revenue_change_pct_low: float   # using the CI bound least favourable to the move
    revenue_change_pct_high: float  # using the CI bound most favourable to the move


def revenue_change_pct(current_price: float, new_price: float, elasticity: float) -> float:
    """Predicted % change in revenue when moving price, under constant elasticity."""
    return 100.0 * ((new_price / current_price) ** (1.0 + elasticity) - 1.0)


def profit_maximising_price(unit_cost: float, elasticity: float, low: float, high: float) -> float:
    """Profit-maximising price for constant elasticity, clipped to [low, high]."""
    if unit_cost < 0:
        raise ValueError("unit_cost must be non-negative")
    if elasticity >= -1.0:
        return high  # profit keeps rising with price inside the range
    return float(np.clip(unit_cost * elasticity / (1.0 + elasticity), low, high))


def recommend(
    elasticity: float,
    ci_low: float,
    ci_high: float,
    current_price: float,
    price_low: float,
    price_high: float,
    unit_cost: float | None = None,
    max_step: float = 0.10,
) -> Recommendation:
    """Recommend a price for one product. See module docstring for the rules."""
    if not 0 < max_step <= 1:
        raise ValueError("max_step must be in (0, 1]")

    def result(action: str, price: float, reason: str) -> Recommendation:
        changes = [revenue_change_pct(current_price, price, b) for b in (elasticity, ci_low, ci_high)]
        return Recommendation(action, round(price, 2), reason, changes[0], min(changes), max(changes))

    if elasticity >= 0:
        return result(IMPLAUSIBLE, current_price, "estimate is not negative; likely confounded")
    if elasticity < -MAX_PLAUSIBLE_MAGNITUDE:
        return result(IMPLAUSIBLE, current_price, "estimate is implausibly large; likely confounded")
    if ci_low <= -1.0 <= ci_high:
        return result(HOLD, current_price, "confidence interval includes -1; direction unclear")

    if unit_cost is not None:
        if ci_high >= 0:
            return result(HOLD, current_price, "confidence interval includes 0; profit optimum unclear")
        target = profit_maximising_price(unit_cost, elasticity, price_low, price_high)
        reason = "profit-maximising price for the given unit cost"
    elif ci_high < -1.0:
        # never above the current price, even if it sits below the usual range
        target, reason = min(price_low, current_price), "demand is elastic; revenue rises as price falls"
    else:
        target, reason = max(price_high, current_price), "demand is inelastic; revenue rises as price rises"

    # move at most max_step from the current price
    target = float(np.clip(target, current_price * (1 - max_step), current_price * (1 + max_step)))
    if abs(target - current_price) < 0.005:
        return result(HOLD, current_price, "current price is already at the recommended level")
    return result(RAISE if target > current_price else LOWER, target, reason)


def recommend_all(
    fits: pd.DataFrame, unit_cost_share: float | None = None, max_step: float = 0.10
) -> pd.DataFrame:
    """Apply `recommend` to every row of a fits table.

    `unit_cost_share`, if given, sets each product's unit cost to that share of
    its current price (the data contain no cost information).
    """
    rows = []
    for f in fits.itertuples(index=False):
        cost = None if unit_cost_share is None else unit_cost_share * f.current_price
        rec = recommend(f.elasticity, f.ci_low, f.ci_high, f.current_price, f.price_low, f.price_high, cost, max_step)
        rows.append(
            {
                "stock_code": f.stock_code,
                "action": rec.action,
                "current_price": round(f.current_price, 2),
                "recommended_price": rec.recommended_price,
                "elasticity": round(f.elasticity, 3),
                "ci_low": round(f.ci_low, 3),
                "ci_high": round(f.ci_high, 3),
                "revenue_change_pct": round(rec.revenue_change_pct, 1),
                "revenue_change_pct_low": round(rec.revenue_change_pct_low, 1),
                "revenue_change_pct_high": round(rec.revenue_change_pct_high, 1),
                "n_weeks": f.n_weeks,
                "reason": rec.reason,
            }
        )
    return pd.DataFrame(rows)
