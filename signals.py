"""Entry logic: three trend/level/trigger gates plus two quality filters.

Every indicator here is CAUSAL — the value at bar i uses only bars <= i.
A signal computed on bar i's close is executed at bar i+1's open. The engine
enforces that separation; this module only produces per-bar boolean columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- indicators

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adr_pct(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Average daily range as a percentage of close."""
    rng = (df["high"] - df["low"]) / df["close"]
    return rng.rolling(n, min_periods=n).mean() * 100.0


def rolling_return(s: pd.Series, n: int) -> pd.Series:
    return s / s.shift(n) - 1.0


# ---------------------------------------------------------------- gates

def trend_gate(df: pd.DataFrame, rise_lookback: int = 3) -> pd.Series:
    """EMA10 > EMA20 > EMA50, with EMA20 and EMA50 both rising."""
    e10, e20, e50 = df["ema10"], df["ema20"], df["ema50"]
    stacked = (e10 > e20) & (e20 > e50)
    rising = (e20 > e20.shift(rise_lookback)) & (e50 > e50.shift(rise_lookback))
    return (stacked & rising).fillna(False)


def level_gate(df: pd.DataFrame, max_atr: float = 1.5) -> pd.Series:
    """Close sits 0 to `max_atr` ATR above EMA20 — a pullback, not a chase."""
    dist = (df["close"] - df["ema20"]) / df["atr"]
    return ((dist >= 0.0) & (dist <= max_atr)).fillna(False)


def trigger_gate(df: pd.DataFrame, vol_mult: float = 1.0) -> pd.Series:
    """Bullish engulfing or hammer, on above-average volume."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    po, pc = o.shift(1), c.shift(1)

    engulfing = (c > o) & (pc < po) & (c >= po) & (o <= pc)

    body = (c - o).abs()
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)
    hammer = (lower_wick >= 2 * body) & (upper_wick <= body) & (c > o)

    vol_ok = df["volume"] > (df["volume"].rolling(20, min_periods=20).mean() * vol_mult)
    return ((engulfing | hammer) & vol_ok).fillna(False)


# ---------------------------------------------------------------- filters

def overhead_room(df: pd.DataFrame, lookback: int = 60) -> pd.Series:
    """Distance from close up to the highest high of the prior `lookback` bars,
    measured in ATRs. Bars at a new high get +inf (clear sky above)."""
    prior_high = df["high"].shift(1).rolling(lookback, min_periods=20).max()
    room = (prior_high - df["close"]) / df["atr"]
    # already above the prior high -> unobstructed
    room = room.where(df["close"] < prior_high, np.inf)
    return room


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach every indicator and gate column. Input needs open/high/low/close/volume."""
    out = df.copy()
    out["ema10"] = ema(out["close"], 10)
    out["ema20"] = ema(out["close"], 20)
    out["ema50"] = ema(out["close"], 50)
    out["atr"] = atr(out, cfg.get("atr_period", 14))
    out["adr_pct"] = adr_pct(out, 20)
    out["ret_63"] = rolling_return(out["close"], cfg.get("rs_lookback", 63))
    out["room_atr"] = overhead_room(out, cfg.get("room_lookback", 60))

    out["g_trend"] = trend_gate(out, cfg.get("rise_lookback", 3))
    out["g_level"] = level_gate(out, cfg.get("level_max_atr", 1.5))
    out["g_trigger"] = trigger_gate(out, cfg.get("vol_mult", 1.0))

    out["f_adr"] = (out["adr_pct"] >= cfg.get("min_adr_pct", 3.0)).fillna(False)
    out["f_room"] = (out["room_atr"] >= cfg.get("min_room_atr", 3.0)).fillna(False)

    # stop sits below the signal bar's low, padded
    out["stop_px"] = out["low"] - out["atr"] * cfg.get("stop_atr_pad", 0.25)
    return out
