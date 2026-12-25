"""Logic tests with hand-computed expectations (small fixtures, not real data)."""
import numpy as np
import pandas as pd
import pytest

from elasticity.data import drop_partial_weeks, market_index, weekly_panel
from elasticity.model import Filters, fit_product, ols, qualifies
from elasticity.recommend import (
    HOLD, IMPLAUSIBLE, LOWER, RAISE, profit_maximising_price, recommend, revenue_change_pct,
)


def test_ols_recovers_exact_line():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    res = ols(np.column_stack([np.ones(4), x]), 2 + 3 * x)
    assert res.coef == pytest.approx([2.0, 3.0])
    assert res.r2 == pytest.approx(1.0)
    assert res.dof == 2
    assert res.se == pytest.approx([0.0, 0.0], abs=1e-9)


def test_ols_standard_error_matches_hand_calculation():
    # y = [1, 2, 2] on x = [0, 1, 2]: slope 0.5, residuals (1/6, -1/3, 1/6),
    # sigma^2 = (1/6)/1, Sxx = 2 -> se(slope) = sqrt(1/12)
    res = ols(np.column_stack([np.ones(3), [0.0, 1.0, 2.0]]), np.array([1.0, 2.0, 2.0]))
    assert res.coef[1] == pytest.approx(0.5)
    assert res.se[1] == pytest.approx(np.sqrt(1 / 12))


def test_ols_needs_more_rows_than_columns():
    with pytest.raises(ValueError):
        ols(np.ones((2, 2)), np.ones(2))


def _extract(rows):
    return pd.DataFrame(rows, columns=["stock_code", "week_start", "unit_price", "quantity", "invoice_lines"]).assign(
        week_start=lambda d: pd.to_datetime(d["week_start"])
    )


def test_weekly_panel_uses_line_weighted_median_price():
    # three ordinary lines at 1.00 and one bulk line at 0.50
    panel = weekly_panel(_extract([["A", "2011-01-03", 0.50, 100, 1], ["A", "2011-01-03", 1.00, 30, 3]]))
    assert len(panel) == 1
    row = panel.iloc[0]
    assert row["quantity"] == 130 and row["invoice_lines"] == 4
    assert row["price"] == 1.00  # a quantity-weighted mean would give 0.62


def test_weekly_panel_tie_takes_lower_price_and_keeps_weeks_apart():
    panel = weekly_panel(_extract([
        ["A", "2011-01-03", 1.0, 5, 1], ["A", "2011-01-03", 2.0, 5, 1],
        ["A", "2011-01-10", 2.0, 7, 2], ["B", "2011-01-03", 9.0, 1, 1],
    ])).set_index(["stock_code", "week_start"])
    assert panel.loc[("A", pd.Timestamp("2011-01-03")), "price"] == 1.0
    assert panel.loc[("A", pd.Timestamp("2011-01-10")), "price"] == 2.0
    assert panel.loc[("B", pd.Timestamp("2011-01-03")), "quantity"] == 1


def test_drop_partial_weeks_removes_low_volume_week():
    panel = pd.DataFrame({
        "stock_code": ["A"] * 4,
        "week_start": pd.to_datetime(["2011-01-03", "2011-01-10", "2011-01-17", "2011-01-24"]),
        "quantity": [100, 110, 90, 10], "invoice_lines": [5, 5, 5, 1], "price": [1.0] * 4,
    })
    kept = drop_partial_weeks(panel, min_share=0.5)
    assert list(kept["quantity"]) == [100, 110, 90]
    assert market_index(kept).sum() == 300


@pytest.mark.parametrize("prices, expected", [
    ([1.0, 1.2, 1.4] * 3, "too_few_weeks"),
    ([1.0, 2.0] * 10, "too_few_price_levels"),
    ([1.00] * 18 + [1.01, 1.02], "too_little_price_variation"),
    ([1.0, 1.2, 1.4, 1.6] * 5, "ok"),
])
def test_qualifies(prices, expected):
    ok, reason = qualifies(np.array(prices), Filters(min_weeks=20, min_price_levels=3, min_price_ratio=1.10))
    assert reason == expected and ok == (expected == "ok")


def test_fit_product_recovers_known_elasticity():
    # exact data from q = 1000 * p**-2 * M**1
    prices = np.array([1.0, 1.5, 2.0, 2.5, 1.0, 2.0, 1.5, 2.5])
    market = np.array([100.0, 120.0, 90.0, 150.0, 130.0, 110.0, 95.0, 105.0])
    df = pd.DataFrame({
        "stock_code": "X", "week_start": pd.date_range("2011-01-03", periods=8, freq="7D"),
        "price": prices, "market_quantity": market, "quantity": 1000 * prices ** -2.0 * market,
    })
    fit = fit_product(df)
    assert fit.elasticity == pytest.approx(-2.0)
    assert fit.market_coef == pytest.approx(1.0)
    assert fit.ci_low <= -2.0 <= fit.ci_high
    assert fit.n_weeks == 8 and fit.n_price_levels == 4
    assert fit.current_price == pytest.approx(np.median(prices[-4:]))


def test_revenue_change_formula():
    # b = -2, 10% cut: (0.9)**(-1) - 1 = 11.11%
    assert revenue_change_pct(10.0, 9.0, -2.0) == pytest.approx(11.1111, abs=1e-3)
    # unit elasticity: revenue does not move
    assert revenue_change_pct(10.0, 12.0, -1.0) == pytest.approx(0.0)


def test_profit_maximising_price():
    assert profit_maximising_price(2.0, -3.0, 1.0, 10.0) == pytest.approx(3.0)  # 2 * -3 / -2
    assert profit_maximising_price(2.0, -3.0, 4.0, 10.0) == 4.0   # clipped up
    assert profit_maximising_price(2.0, -0.5, 1.0, 10.0) == 10.0  # inelastic: top of range
    with pytest.raises(ValueError):
        profit_maximising_price(-1.0, -3.0, 1.0, 10.0)


def test_recommend_elastic_lowers_by_at_most_one_step():
    rec = recommend(-2.0, -2.5, -1.5, current_price=10.0, price_low=5.0, price_high=12.0)
    assert rec.action == LOWER and rec.recommended_price == 9.0
    assert rec.revenue_change_pct == pytest.approx(11.1111, abs=1e-3)
    assert rec.revenue_change_pct_low < rec.revenue_change_pct < rec.revenue_change_pct_high


def test_recommend_inelastic_raises_but_not_past_observed_range():
    rec = recommend(-0.4, -0.7, -0.1, current_price=10.0, price_low=8.0, price_high=10.5)
    assert rec.action == RAISE and rec.recommended_price == 10.5


def test_recommend_holds_when_direction_unclear_or_at_bound():
    assert recommend(-1.1, -1.6, -0.6, 10.0, 8.0, 12.0).action == HOLD
    assert recommend(-2.0, -2.5, -1.5, 5.0, 5.0, 12.0).action == HOLD  # already at the low end


def test_recommend_refuses_implausible_estimates():
    assert recommend(0.7, -0.2, 1.6, 10.0, 8.0, 12.0).action == IMPLAUSIBLE
    assert recommend(-9.0, -14.0, -4.0, 10.0, 8.0, 12.0).action == IMPLAUSIBLE


def test_recommend_with_unit_cost_targets_profit_optimum():
    # cost 6, b = -3 -> p* = 9; within a 20% step of 10
    rec = recommend(-3.0, -3.5, -2.5, 10.0, 5.0, 12.0, unit_cost=6.0, max_step=0.2)
    assert rec.action == LOWER and rec.recommended_price == 9.0
    with pytest.raises(ValueError):
        recommend(-3.0, -3.5, -2.5, 10.0, 5.0, 12.0, max_step=0.0)


def test_recommend_never_raises_price_for_elastic_demand():
    # current price sits below the usual range: elastic demand must not produce a "raise"
    rec = recommend(-2.0, -2.5, -1.5, current_price=4.0, price_low=5.0, price_high=12.0)
    assert rec.action == HOLD and rec.recommended_price == 4.0
    # and inelastic demand above the usual range must not produce a "lower"
    assert recommend(-0.4, -0.7, -0.1, current_price=13.0, price_low=8.0, price_high=12.0).action == HOLD
