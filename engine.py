"""Multi-symbol portfolio engine.

The thing single-symbol backtesters cannot show you: when nine setups fire on
the same day and you hold five slots, which four do you skip — and what did
skipping them cost? Every position here draws on one shared equity balance.

Execution model
---------------
Signals are computed on bar i's close and executed at bar i+1's open.
Within a bar the order is: gap exits -> new entries -> intraday stop/target
-> time stop at close. Stop and target on the same bar resolve to the stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Config:
    # risk
    risk_pct: float = 1.0            # per trade, % of equity
    max_slots: int = 5               # concurrent positions == max open risk %
    min_rr: float = 2.5              # target = entry + min_rr * risk
    max_hold_bars: int = 10          # time stop
    min_shares: int = 10             # sizing granularity floor

    # circuit breakers, % of period-start equity, on realised P&L
    daily_stop_pct: float = 2.0
    weekly_stop_pct: float = 5.0
    monthly_stop_pct: float = 10.0
    max_entries_per_day: int = 4

    # margin
    overnight_leverage: float = 2.0

    # costs
    slippage_bps: float = 5.0
    commission_per_trade: float = 0.0

    # account
    initial_equity: float = 10000.0
    compounding: bool = True


@dataclass
class Position:
    symbol: str
    entry_date: pd.Timestamp
    entry_px: float
    stop_px: float
    target_px: float
    shares: int
    risk_per_share: float
    bars_held: int = 0

    @property
    def risk_dollars(self) -> float:
        return self.shares * self.risk_per_share


@dataclass
class Trade:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_px: float
    exit_px: float
    shares: int
    risk_per_share: float
    reason: str
    bars_held: int

    @property
    def pnl(self) -> float:
        return (self.exit_px - self.entry_px) * self.shares

    @property
    def r_multiple(self) -> float:
        if self.risk_per_share <= 0:
            return 0.0
        return (self.exit_px - self.entry_px) / self.risk_per_share


class PortfolioBacktester:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    # ------------------------------------------------------------ helpers

    def _slip(self, px: float, side: str) -> float:
        adj = px * self.cfg.slippage_bps / 10_000.0
        return px + adj if side == "buy" else px - adj

    def _size(self, equity: float, entry: float, stop: float) -> int:
        """Shares at fixed fractional risk, or 0 if the trade is unsizable."""
        rps = entry - stop
        if not np.isfinite(rps) or rps <= 0:
            return 0
        # granularity: risk per share must be small enough for >= min_shares
        if rps > equity * (self.cfg.risk_pct / 100.0) / self.cfg.min_shares:
            return 0
        base = equity if self.cfg.compounding else self.cfg.initial_equity
        return int(math.floor(base * (self.cfg.risk_pct / 100.0) / rps))

    # ------------------------------------------------------------ main loop

    def run(self, panel: dict[str, pd.DataFrame], bench: pd.Series) -> dict:
        """`panel` maps symbol -> feature dataframe (from signals.build_features).
        `bench` is the benchmark's rolling 63-bar return, indexed by date."""
        cfg = self.cfg
        dates = sorted(set().union(*[set(df.index) for df in panel.values()]))
        dates = [d for d in dates if d in bench.index]

        equity = cfg.initial_equity
        cash = cfg.initial_equity
        open_pos: dict[str, Position] = {}
        pending: list[dict] = []
        trades: list[Trade] = []
        curve: list[dict] = []

        day_start_eq = week_start_eq = month_start_eq = equity
        day_pnl = week_pnl = month_pnl = 0.0
        halt_week = halt_month = False
        breaker_hits = {"daily": 0, "weekly": 0, "monthly": 0}
        skipped_no_slot = 0
        cur_week = cur_month = None

        for d in dates:
            # ---- period rollovers
            iso = d.isocalendar()
            wk, mo = (iso[0], iso[1]), (d.year, d.month)
            if wk != cur_week:
                cur_week, week_start_eq, week_pnl, halt_week = wk, equity, 0.0, False
            if mo != cur_month:
                cur_month, month_start_eq, month_pnl, halt_month = mo, equity, 0.0, False
            day_start_eq, day_pnl, halt_day = equity, 0.0, False

            bars = {s: panel[s].loc[d] for s in panel if d in panel[s].index}

            def close_out(pos: Position, px: float, reason: str):
                nonlocal cash, day_pnl, week_pnl, month_pnl
                px = self._slip(px, "sell")
                t = Trade(pos.symbol, pos.entry_date, d, pos.entry_px, px,
                          pos.shares, pos.risk_per_share, reason, pos.bars_held)
                trades.append(t)
                cash += pos.shares * px - cfg.commission_per_trade
                day_pnl += t.pnl
                week_pnl += t.pnl
                month_pnl += t.pnl
                del open_pos[pos.symbol]

            # ---- 1. gap exits at the open
            for sym in list(open_pos):
                if sym not in bars:
                    continue
                pos, bar = open_pos[sym], bars[sym]
                if bar["open"] <= pos.stop_px:
                    close_out(pos, bar["open"], "gap_stop")

            # ---- 2. entries at the open, best-ranked first
            entries_today = 0
            for order in pending:
                sym = order["symbol"]
                if entries_today >= cfg.max_entries_per_day:
                    break
                if len(open_pos) >= cfg.max_slots:
                    skipped_no_slot += 1
                    continue
                if sym in open_pos or sym not in bars:
                    continue

                entry = self._slip(bars[sym]["open"], "buy")
                stop = order["stop"]
                if entry <= stop:
                    continue
                shares = self._size(equity, entry, stop)
                if shares < cfg.min_shares:
                    continue

                cost = shares * entry
                exposure = sum(p.shares * bars[p.symbol]["close"]
                               for p in open_pos.values() if p.symbol in bars)
                if exposure + cost > equity * cfg.overnight_leverage:
                    continue

                rps = entry - stop
                open_pos[sym] = Position(sym, d, entry, stop,
                                         entry + cfg.min_rr * rps, shares, rps)
                cash -= cost + cfg.commission_per_trade
                entries_today += 1
            pending = []

            # ---- 3. intraday stop / target
            for sym in list(open_pos):
                if sym not in bars:
                    continue
                pos, bar = open_pos[sym], bars[sym]
                if pos.entry_date == d and bar["low"] > pos.stop_px and bar["high"] < pos.target_px:
                    continue
                if bar["low"] <= pos.stop_px:            # pessimistic precedence
                    close_out(pos, pos.stop_px, "stop")
                elif bar["high"] >= pos.target_px:
                    close_out(pos, pos.target_px, "target")

            # ---- 4. time stop at the close
            for sym in list(open_pos):
                if sym not in bars:
                    continue
                pos = open_pos[sym]
                if pos.entry_date != d:
                    pos.bars_held += 1
                if pos.bars_held >= cfg.max_hold_bars:
                    close_out(pos, bars[sym]["close"], "time")

            # ---- 5. mark to market
            mtm = sum(p.shares * bars[p.symbol]["close"]
                      for p in open_pos.values() if p.symbol in bars)
            equity = cash + mtm
            curve.append({"date": d, "equity": equity, "open_positions": len(open_pos)})

            # ---- 6. breakers (realised P&L against period-start equity)
            if day_pnl <= -day_start_eq * cfg.daily_stop_pct / 100.0:
                halt_day = True
                breaker_hits["daily"] += 1
            if not halt_week and week_pnl <= -week_start_eq * cfg.weekly_stop_pct / 100.0:
                halt_week = True
                breaker_hits["weekly"] += 1
            if not halt_month and month_pnl <= -month_start_eq * cfg.monthly_stop_pct / 100.0:
                halt_month = True
                breaker_hits["monthly"] += 1

            # ---- 7. signals from today's close, queued for tomorrow
            if not (halt_day or halt_week or halt_month):
                cands = []
                b = bench.loc[d]
                for sym, bar in bars.items():
                    if sym in open_pos:
                        continue
                    if not (bar["g_trend"] and bar["g_level"] and bar["g_trigger"]):
                        continue
                    if not (bar["f_adr"] and bar["f_room"]):
                        continue
                    rs = bar["ret_63"] - b
                    if not np.isfinite(rs) or rs <= 0:
                        continue
                    if not np.isfinite(bar["stop_px"]):
                        continue
                    cands.append({"symbol": sym, "stop": bar["stop_px"], "rs": rs})
                pending = sorted(cands, key=lambda x: -x["rs"])

        return {
            "trades": trades,
            "curve": pd.DataFrame(curve).set_index("date") if curve else pd.DataFrame(),
            "final_equity": equity,
            "breaker_hits": breaker_hits,
            "skipped_no_slot": skipped_no_slot,
            "config": cfg,
        }
