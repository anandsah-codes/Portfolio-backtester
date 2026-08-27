#!/usr/bin/env python3
"""Run the portfolio backtest.

    python run_portfolio.py --data data/csv --bench SPY
    python run_portfolio.py --synthetic          # pipeline smoke test only
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from apex.engine import Config, PortfolioBacktester
from apex.metrics import bootstrap, report, summarize
from apex.signals import build_features, rolling_return

COLMAP = {
    "date": "date", "time": "date", "timestamp": "date", "datetime": "date",
    "open": "open", "high": "high", "low": "low",
    "close": "close", "adj close": "close", "adj_close": "close",
    "volume": "volume", "vol": "volume",
}


def load_csv(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    df.columns = [COLMAP.get(str(c).strip().lower(), str(c).strip().lower())
                  for c in df.columns]
    need = {"date", "open", "high", "low", "close", "volume"}
    if not need.issubset(df.columns):
        return None
    df = df.loc[:, ~df.columns.duplicated()]
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df if len(df) >= 120 else None


def load_universe(folder: str) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        sym = os.path.splitext(os.path.basename(p))[0].upper()
        df = load_csv(p)
        if df is not None:
            out[sym] = df
    return out


def synthetic_universe(n_symbols=40, n_days=520, seed=7) -> dict[str, pd.DataFrame]:
    """Trending-with-pullbacks random walks. Pipeline validation ONLY —
    any performance number produced from this is meaningless."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    uni = {}
    for i in range(n_symbols):
        drift = rng.uniform(-0.0002, 0.0010)
        vol = rng.uniform(0.014, 0.032)
        rets = rng.normal(drift, vol, n_days)
        j = 60
        while True:
            j += int(rng.integers(20, 45))
            if j >= n_days - 12:
                break
            ln = min(int(rng.integers(3, 6)), n_days - j)
            rets[j:j + ln] = -rng.uniform(0.010, 0.022) * rng.uniform(0.7, 1.3, ln)
            rets[j + ln:j + ln + 4] += 0.008
        close = rng.uniform(15, 90) * np.exp(np.cumsum(rets))
        spread = close * rng.uniform(0.025, 0.055, n_days)
        op = close * (1 + rng.normal(0, 0.012, n_days))
        hi = np.maximum(op, close) + spread * rng.uniform(0.2, 0.6, n_days)
        lo = np.minimum(op, close) - spread * rng.uniform(0.2, 0.6, n_days)
        uni[f"SYN{i:03d}"] = pd.DataFrame(
            {"open": op, "high": hi, "low": lo, "close": close,
             "volume": rng.lognormal(14.5, 0.45, n_days)}, index=dates)
    return uni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder of per-ticker CSVs")
    ap.add_argument("--bench", default="SPY")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--equity", type=float, default=10000.0)
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--rr", type=float, default=2.5)
    ap.add_argument("--hold", type=int, default=10)
    ap.add_argument("--diagnose", action="store_true", help="print the candidate funnel")
    args = ap.parse_args()

    if args.synthetic or not args.data:
        print(">> SYNTHETIC DATA — pipeline test only. Results are MEANINGLESS.\n")
        uni = synthetic_universe()
        bench_close = pd.concat([d["close"] for d in uni.values()], axis=1).mean(axis=1)
    else:
        uni = load_universe(args.data)
        if args.bench not in uni:
            raise SystemExit(f"benchmark {args.bench} not found in {args.data}")
        bench_close = uni.pop(args.bench)["close"]
        print(f">> loaded {len(uni)} symbols, benchmark {args.bench}")

    fcfg = {}
    panel = {s: build_features(df, fcfg) for s, df in uni.items()}
    bench = rolling_return(bench_close, 63)

    if args.diagnose:
        tot = sum(len(p) for p in panel.values())
        print(f"\nFUNNEL  ({len(panel)} symbols, {tot:,} bar-observations)")
        cum = None
        for c, label in [("g_trend", "trend gate"), ("g_level", "level gate"),
                         ("g_trigger", "trigger gate"), ("f_adr", "ADR >= 3%"),
                         ("f_room", "room >= 3 ATR")]:
            alone = sum(int(p[c].sum()) for p in panel.values())
            cum = {s: (p[c] if cum is None else cum[s] & p[c]) for s, p in panel.items()}
            joint = sum(int(v.sum()) for v in cum.values())
            print(f"  {label:16} alone {alone:7,} ({100*alone/tot:5.2f}%)"
                  f"   cumulative {joint:6,} ({100*joint/tot:5.3f}%)")
        print()

    cfg = Config(initial_equity=args.equity, max_slots=args.slots,
                 min_rr=args.rr, max_hold_bars=args.hold)
    result = PortfolioBacktester(cfg).run(panel, bench)

    print(report(result))
    m = summarize(result)
    if m.get("trades", 0) >= 30:
        print("\nBootstrap (2000 resampled paths):")
        for k, v in bootstrap(result).items():
            print(f"  {k:24} {v}")

    os.makedirs("reports", exist_ok=True)
    if result["trades"]:
        pd.DataFrame([vars(t) | {"R": round(t.r_multiple, 3), "pnl": round(t.pnl, 2)}
                      for t in result["trades"]]).to_csv("reports/trades.csv", index=False)
        result["curve"].to_csv("reports/equity_curve.csv")
        print("\nWrote reports/trades.csv and reports/equity_curve.csv")


if __name__ == "__main__":
    main()
