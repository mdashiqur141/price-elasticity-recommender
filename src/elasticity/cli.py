"""Command line interface: python -m elasticity {summary,recommend,evaluate}."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import DEFAULT_DATA, DEFAULT_PRODUCTS, drop_partial_weeks, load_extract, load_products, market_index, weekly_panel
from .model import Filters, attach_market, evaluate_out_of_sample, fit_all, summarise_evaluation
from .recommend import recommend_all


def build_panel(data_path: Path) -> pd.DataFrame:
    """Load the extract and return the weekly panel with the market index attached."""
    panel = drop_partial_weeks(weekly_panel(load_extract(data_path)))
    return attach_market(panel, market_index(panel))


def _filters(args: argparse.Namespace) -> Filters:
    return Filters(args.min_weeks, args.min_price_levels, args.min_price_ratio)


def cmd_summary(args: argparse.Namespace) -> None:
    panel = build_panel(args.data)
    fits, outcome = fit_all(panel, _filters(args))
    print(f"products in data        {panel['stock_code'].nunique():>6,d}")
    print(f"weeks used              {panel['week_start'].nunique():>6,d}")
    for reason, n in sorted(outcome.items(), key=lambda kv: -kv[1]):
        print(f"  {reason:28s}{n:>6,d}")
    if fits.empty:
        return
    q = fits["elasticity"].quantile([0.25, 0.5, 0.75])
    print(f"elasticity quartiles    {q.iloc[0]:.2f} / {q.iloc[1]:.2f} / {q.iloc[2]:.2f}")
    print(f"negative estimates      {(fits['elasticity'] < 0).mean():.1%}")
    print(f"CI entirely below 0     {(fits['ci_high'] < 0).mean():.1%}")
    print(f"CI entirely above 0     {(fits['ci_low'] > 0).mean():.1%}")
    print(f"median R-squared        {fits['r2'].median():.2f}")
    _write(fits, args.out, "elasticities.csv")


def cmd_recommend(args: argparse.Namespace) -> None:
    panel = build_panel(args.data)
    fits, _ = fit_all(panel, _filters(args))
    recs = recommend_all(fits, args.unit_cost_share, args.max_step)
    names = load_products(args.products)
    recs.insert(1, "description", recs["stock_code"].map(names))
    print(recs["action"].value_counts().to_string())
    movers = recs[recs["action"].isin(["raise", "lower"])].copy()
    movers = movers.sort_values("revenue_change_pct_low", ascending=False).head(args.top)
    cols = ["stock_code", "description", "action", "current_price", "recommended_price",
            "elasticity", "ci_low", "ci_high", "revenue_change_pct", "revenue_change_pct_low"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 34):
        print(movers[cols].to_string(index=False))
    _write(recs, args.out, "recommendations.csv")


def cmd_evaluate(args: argparse.Namespace) -> None:
    panel = build_panel(args.data)
    ev = evaluate_out_of_sample(panel, _filters(args), args.train_share)
    for k, v in summarise_evaluation(ev).items():
        print(f"{k:28s}{v:>8.3f}" if isinstance(v, float) else f"{k:28s}{v:>8d}")
    _write(ev, args.out, "evaluation.csv")


def _write(df: pd.DataFrame, out: Path | None, name: str) -> None:
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / name, index=False)
        print(f"wrote {out / name}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="elasticity", description="Price elasticity estimates and price recommendations.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--products", type=Path, default=DEFAULT_PRODUCTS)
    ap.add_argument("--out", type=Path, default=None, help="folder for CSV output (optional)")
    ap.add_argument("--min-weeks", type=int, default=Filters.min_weeks)
    ap.add_argument("--min-price-levels", type=int, default=Filters.min_price_levels)
    ap.add_argument("--min-price-ratio", type=float, default=Filters.min_price_ratio)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", help="how many products qualify and what the estimates look like").set_defaults(func=cmd_summary)
    rec = sub.add_parser("recommend", help="price recommendation per qualifying product")
    rec.add_argument("--unit-cost-share", type=float, default=None,
                     help="assume unit cost = this share of current price and maximise profit instead of revenue")
    rec.add_argument("--max-step", type=float, default=0.10,
                     help="largest allowed price move as a share of current price (default 0.10)")
    rec.add_argument("--top", type=int, default=15)
    rec.set_defaults(func=cmd_recommend)
    ev = sub.add_parser("evaluate", help="time-ordered hold-out check against baselines")
    ev.add_argument("--train-share", type=float, default=0.7)
    ev.set_defaults(func=cmd_evaluate)
    args = ap.parse_args(argv)
    args.func(args)
