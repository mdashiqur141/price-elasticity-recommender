"""Tests that run the full pipeline on the vendored UCI Online Retail extract."""
import pandas as pd
import pytest

from elasticity.cli import build_panel, main
from elasticity.data import DEFAULT_DATA, load_extract, load_products, weekly_panel
from elasticity.model import Filters, evaluate_out_of_sample, fit_all, summarise_evaluation
from elasticity.recommend import recommend_all


@pytest.fixture(scope="module")
def extract():
    return load_extract()


@pytest.fixture(scope="module")
def panel():
    return build_panel(DEFAULT_DATA)


@pytest.fixture(scope="module")
def fits(panel):
    return fit_all(panel)


def test_extract_shape_and_cleaning_rules(extract):
    assert len(extract) == 160_709
    assert extract["stock_code"].nunique() == 3_786
    assert (extract["quantity"] > 0).all() and (extract["unit_price"] > 0).all()
    assert extract["stock_code"].str.fullmatch(r"\d{5}[A-Z]*").all()
    assert not extract.duplicated(["stock_code", "week_start", "unit_price"]).any()


def test_extract_weeks_are_mondays_in_the_published_date_range(extract):
    weeks = extract["week_start"]
    assert (weeks.dt.day_of_week == 0).all()
    assert weeks.min() == pd.Timestamp("2010-11-29")  # data start 2010-12-01
    assert weeks.max() == pd.Timestamp("2011-12-05")  # data end 2011-12-09
    assert weeks.nunique() == 53


def test_every_product_has_a_description(extract):
    names = load_products()
    assert set(extract["stock_code"]) <= set(names.index)


def test_panel_is_one_row_per_product_week_with_an_observed_price(extract, panel):
    assert not panel.duplicated(["stock_code", "week_start"]).any()
    full = weekly_panel(extract)
    assert full["quantity"].sum() == extract["quantity"].sum()
    observed = set(zip(extract["stock_code"], extract["week_start"], extract["unit_price"]))
    sample = panel.sample(500, random_state=0)
    assert all((r.stock_code, r.week_start, r.price) in observed for r in sample.itertuples())


def test_partial_weeks_are_dropped(panel):
    market = panel.groupby("week_start")["market_quantity"].first()
    assert market.min() >= 0.5 * market.median()
    assert panel["week_start"].nunique() < 53


def test_qualification_counts_cover_every_product(panel, fits):
    table, outcome = fits
    assert sum(outcome.values()) == panel["stock_code"].nunique()
    assert outcome["ok"] == len(table)
    # most products do not have enough price variation to estimate anything
    assert 0.2 < outcome["ok"] / sum(outcome.values()) < 0.4


def test_estimates_are_mostly_negative_with_valid_intervals(fits):
    table, _ = fits
    assert (table["ci_low"] <= table["elasticity"]).all() and (table["elasticity"] <= table["ci_high"]).all()
    assert (table["elasticity"] < 0).mean() > 0.9
    assert -2.5 < table["elasticity"].median() < -1.0
    assert (table["price_low"] <= table["price_high"]).all()


def test_stricter_filters_keep_fewer_products(panel, fits):
    strict, _ = fit_all(panel, Filters(min_weeks=30, min_price_levels=4, min_price_ratio=1.25))
    assert 0 < len(strict) < len(fits[0])
    assert set(strict["stock_code"]) <= set(fits[0]["stock_code"])


def test_price_model_beats_both_baselines_out_of_sample(panel):
    summary = summarise_evaluation(evaluate_out_of_sample(panel))
    assert summary["products"] > 500
    assert summary["median_mae_price"] < summary["median_mae_market"] < summary["median_mae_baseline"]
    assert summary["share_price_beats_market"] > 0.5


def test_recommendations_respect_step_and_observed_range(fits):
    table, _ = fits
    recs = recommend_all(table, max_step=0.10)
    assert len(recs) == len(table)
    assert set(recs["action"]) <= {"raise", "lower", "hold", "no_recommendation"}
    moved = recs[recs["action"].isin(["raise", "lower"])].merge(table, on="stock_code")
    # at most one 10% step from the current price (prices are rounded to the cent)
    assert (moved["recommended_price"] >= moved["current_price_y"] * 0.9 - 0.0051).all()
    assert (moved["recommended_price"] <= moved["current_price_y"] * 1.1 + 0.0051).all()
    lower, up = moved[moved["action"] == "lower"], moved[moved["action"] == "raise"]
    assert len(lower) > 0 and len(up) > 0
    assert (lower["recommended_price"] >= lower["price_low"] - 0.0051).all()
    assert (up["recommended_price"] <= up["price_high"] + 0.0051).all()
    # lowering is only recommended for elastic demand, raising only for inelastic demand
    assert (lower["ci_high_y"] < -1).all()
    assert (up["ci_low_y"] > -1).all()
    held = recs[recs["action"].isin(["hold", "no_recommendation"])]
    assert (held["recommended_price"] == held["current_price"]).all()


def test_cli_writes_output_files(tmp_path, capsys):
    main(["--out", str(tmp_path), "recommend", "--top", "3"])
    assert "hold" in capsys.readouterr().out
    out = pd.read_csv(tmp_path / "recommendations.csv")
    assert {"stock_code", "action", "recommended_price", "reason"} <= set(out.columns)
