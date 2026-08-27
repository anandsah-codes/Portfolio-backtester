"""Report the numbers that actually decide whether the system is tradeable."""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(result: dict) -> dict:
    trades, curve, cfg = result["trades"], result["curve"], result["config"]
    if not trades:
        return {"trades": 0, "note": "no trades generated"}

    R = np.array([t.r_multiple for t in trades])
    pnl = np.array([t.pnl for t in trades])
    wins, losses = R[R > 0], R[R <= 0]

    # longest losing streak
    streak = worst = 0
    for r in R:
        streak = streak + 1 if r <= 0 else 0
        worst = max(worst, streak)

    eq = curve["equity"]
    dd = (eq / eq.cummax() - 1.0) * 100.0
    years = max(len(curve) / 252.0, 1e-9)
    cagr = ((eq.iloc[-1] / cfg.initial_equity) ** (1 / years) - 1) * 100.0

    gross_win = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl < 0].sum()

    reasons = pd.Series([t.reason for t in trades]).value_counts().to_dict()
    holds = np.array([t.bars_held for t in trades])

    return {
        "trades": len(trades),
        "win_rate_pct": round(len(wins) / len(R) * 100, 1),
        "avg_win_R": round(wins.mean(), 2) if len(wins) else 0.0,
        "avg_loss_R": round(losses.mean(), 2) if len(losses) else 0.0,
        "expectancy_R": round(R.mean(), 3),
        "expectancy_usd": round(pnl.mean(), 2),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else np.inf,
        "max_drawdown_pct": round(dd.min(), 1),
        "longest_losing_streak": int(worst),
        "final_equity": round(result["final_equity"], 2),
        "total_return_pct": round((result["final_equity"] / cfg.initial_equity - 1) * 100, 1),
        "cagr_pct": round(cagr, 1),
        "avg_bars_held": round(holds.mean(), 1),
        "exit_reasons": reasons,
        "breaker_hits": result["breaker_hits"],
        "setups_skipped_no_slot": result["skipped_no_slot"],
        "avg_open_positions": round(curve["open_positions"].mean(), 2),
    }


def report(result: dict) -> str:
    m = summarize(result)
    if m.get("trades", 0) == 0:
        return "No trades generated."
    lines = [
        "=" * 46,
        "  PORTFOLIO BACKTEST",
        "=" * 46,
        f"  Trades                {m['trades']}",
        f"  Win rate              {m['win_rate_pct']}%",
        f"  Avg win               {m['avg_win_R']}R",
        f"  Avg loss              {m['avg_loss_R']}R",
        f"  Expectancy            {m['expectancy_R']}R  (${m['expectancy_usd']}/trade)",
        f"  Profit factor         {m['profit_factor']}",
        "-" * 46,
        f"  Max drawdown          {m['max_drawdown_pct']}%",
        f"  Longest losing streak {m['longest_losing_streak']}",
        f"  Avg bars held         {m['avg_bars_held']}",
        f"  Avg open positions    {m['avg_open_positions']}",
        "-" * 46,
        f"  Final equity          ${m['final_equity']}",
        f"  Total return          {m['total_return_pct']}%",
        f"  CAGR                  {m['cagr_pct']}%",
        "-" * 46,
        f"  Exits                 {m['exit_reasons']}",
        f"  Breakers hit          {m['breaker_hits']}",
        f"  Skipped (no slot)     {m['setups_skipped_no_slot']}",
        "=" * 46,
    ]
    return "\n".join(lines)


def bootstrap(result: dict, n_paths: int = 2000, seed: int = 42) -> dict:
    """Resample the trade sequence to see the distribution of outcomes rather
    than the single path history happened to hand you."""
    trades = result["trades"]
    if len(trades) < 30:
        return {"note": f"only {len(trades)} trades — too few to bootstrap"}

    R = np.array([t.r_multiple for t in trades])
    rng = np.random.default_rng(seed)
    risk = result["config"].risk_pct / 100.0

    finals, dds = [], []
    for _ in range(n_paths):
        path = rng.choice(R, size=len(R), replace=True)
        eq = np.cumprod(1 + path * risk)
        finals.append(eq[-1])
        dds.append(((eq / np.maximum.accumulate(eq)) - 1).min() * 100)

    finals, dds = np.array(finals), np.array(dds)
    return {
        "paths": n_paths,
        "median_multiple": round(float(np.median(finals)), 2),
        "p5_multiple": round(float(np.percentile(finals, 5)), 2),
        "p95_multiple": round(float(np.percentile(finals, 95)), 2),
        "prob_loss_pct": round(float((finals < 1).mean() * 100), 1),
        "median_max_dd_pct": round(float(np.median(dds)), 1),
        "worst_5pct_dd_pct": round(float(np.percentile(dds, 5)), 1),
    }
