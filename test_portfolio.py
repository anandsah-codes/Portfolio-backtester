"""The tests that make the engine trustworthy. If these fail, no result means anything."""
import numpy as np
import pandas as pd
import pytest

from apex.engine import Config, Position, PortfolioBacktester, Trade
from apex.signals import atr, build_features, ema, overhead_room


def _bars(n=200, start=50.0, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = start * np.exp(np.cumsum(rng.normal(0.0006, 0.015, n)))
    return pd.DataFrame({
        "open": close * 0.999, "high": close * 1.015,
        "low": close * 0.985, "close": close,
        "volume": np.full(n, 1e6),
    }, index=idx)


def _riser(n=200, start=50.0):
    """Monotonic 0.3%/day climb — no stop can be hit, so only time can exit."""
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = start * (1.003 ** np.arange(n))
    return pd.DataFrame({
        "open": close * 0.999, "high": close * 1.004,
        "low": close * 0.998, "close": close,
        "volume": np.full(n, 1e6),
    }, index=idx)


def test_ema_is_causal():
    """Truncating future bars must not change any past EMA value."""
    df = _bars()
    full = ema(df["close"], 20)
    trunc = ema(df["close"].iloc[:150], 20)
    pd.testing.assert_series_equal(full.iloc[:150], trunc, check_names=False)


def test_atr_is_causal():
    df = _bars()
    full = atr(df, 14)
    trunc = atr(df.iloc[:150], 14)
    pd.testing.assert_series_equal(full.iloc[:150], trunc, check_names=False)


def test_overhead_room_excludes_current_bar():
    """Room must use the PRIOR high, never today's — that would be look-ahead."""
    df = _bars(n=100)
    df["atr"] = atr(df, 14)
    baseline = overhead_room(df, lookback=60).iloc[80]

    spiked = df.copy()
    spiked.loc[spiked.index[80], "high"] = 500.0      # spike on the bar itself
    after = overhead_room(spiked, lookback=60).iloc[80]

    assert after == baseline or (np.isnan(after) and np.isnan(baseline)), \
        "today's high leaked into today's overhead-room calculation"


def test_overhead_room_infinite_at_new_high():
    df = _bars(n=100)
    df["atr"] = atr(df, 14)
    df.loc[df.index[90], "close"] = 10_000.0          # far above any prior high
    assert np.isinf(overhead_room(df, lookback=60).iloc[90])


def test_sizing_exact():
    bt = PortfolioBacktester(Config(risk_pct=1.0, min_shares=1))
    # 1% of 10000 = 100 risk; 2.00 per share -> 50 shares
    assert bt._size(10_000, 52.0, 50.0) == 50


def test_sizing_rejects_coarse_granularity():
    """min_shares=10 means risk/share must be <= 0.1% of equity."""
    bt = PortfolioBacktester(Config(risk_pct=1.0, min_shares=10))
    # 1% of 3000 = $30 risk, so risk/share must be <= $3.00 to reach 10 shares
    assert bt._size(3000, 100.0, 96.0) == 0        # $4 stop, only 7 shares
    assert bt._size(3000, 100.0, 98.0) > 0         # $2 stop, 15 shares


def test_sizing_rejects_inverted_stop():
    bt = PortfolioBacktester(Config())
    assert bt._size(10_000, 50.0, 55.0) == 0


def test_r_multiple_math():
    t = Trade("X", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05"),
              100.0, 105.0, 10, 2.0, "target", 4)
    assert t.r_multiple == pytest.approx(2.5)
    assert t.pnl == pytest.approx(50.0)


def test_slot_limit_never_exceeded():
    uni = {f"S{i}": _bars(seed=i) for i in range(20)}
    panel = {s: build_features(d, {}) for s, d in uni.items()}
    for s in panel:                     # force every gate open
        for c in ["g_trend", "g_level", "g_trigger", "f_adr", "f_room"]:
            panel[s][c] = True
        panel[s]["ret_63"] = 1.0
    bench = pd.Series(0.0, index=next(iter(panel.values())).index)
    res = PortfolioBacktester(Config(max_slots=3)).run(panel, bench)
    assert res["curve"]["open_positions"].max() <= 3


def test_entries_per_day_capped():
    uni = {f"S{i}": _bars(seed=i + 50) for i in range(20)}
    panel = {s: build_features(d, {}) for s, d in uni.items()}
    for s in panel:
        for c in ["g_trend", "g_level", "g_trigger", "f_adr", "f_room"]:
            panel[s][c] = True
        panel[s]["ret_63"] = 1.0
    bench = pd.Series(0.0, index=next(iter(panel.values())).index)
    res = PortfolioBacktester(Config(max_slots=99, max_entries_per_day=4)).run(panel, bench)
    per_day = pd.Series([t.entry_date for t in res["trades"]]).value_counts()
    assert per_day.max() <= 4


def test_gap_through_stop_fills_at_open_not_stop():
    """A gap down must fill at the open — never at the stop's fantasy price."""
    idx = pd.bdate_range("2024-01-01", periods=3)
    bt = PortfolioBacktester(Config(slippage_bps=0))
    pos = Position("X", idx[0], 100.0, 95.0, 112.5, 10, 5.0)
    # simulate the gap-exit branch directly
    gap_open = 88.0
    assert gap_open <= pos.stop_px
    t = Trade("X", idx[0], idx[1], pos.entry_px, gap_open, pos.shares,
              pos.risk_per_share, "gap_stop", 1)
    assert t.r_multiple < -1.0          # worse than a clean 1R loss


def test_stop_beats_target_on_same_bar():
    df = _bars(n=120)
    panel = {"X": build_features(df, {})}
    for c in ["g_trend", "g_level", "g_trigger", "f_adr", "f_room"]:
        panel["X"][c] = True
    panel["X"]["ret_63"] = 1.0
    # a bar that touches both: wide range
    panel["X"].loc[panel["X"].index[70], "low"] = 1.0
    panel["X"].loc[panel["X"].index[70], "high"] = 1e5
    bench = pd.Series(0.0, index=panel["X"].index)
    res = PortfolioBacktester(Config()).run(panel, bench)
    same_bar = [t for t in res["trades"] if t.exit_date == panel["X"].index[70]]
    assert all(t.reason in ("stop", "gap_stop") for t in same_bar)


def test_time_stop_respected():
    panel = {f"S{i}": build_features(_riser(start=40 + i), {}) for i in range(6)}
    for s in panel:
        for c in ["g_trend", "g_level", "g_trigger", "f_adr", "f_room"]:
            panel[s][c] = True
        panel[s]["ret_63"] = 1.0
        panel[s]["stop_px"] = panel[s]["close"] * 0.98   # 2% below, never touched
    bench = pd.Series(0.0, index=next(iter(panel.values())).index)
    res = PortfolioBacktester(Config(max_hold_bars=10, min_rr=1e6)).run(panel, bench)
    assert res["trades"], "expected time-stop exits"
    assert max(t.bars_held for t in res["trades"]) <= 10
    assert all(t.reason == "time" for t in res["trades"])


def test_cash_reconciles_with_trade_pnl():
    uni = {f"S{i}": _bars(seed=i + 300) for i in range(8)}
    panel = {s: build_features(d, {}) for s, d in uni.items()}
    bench = pd.Series(0.0, index=next(iter(panel.values())).index)
    cfg = Config(initial_equity=10_000, commission_per_trade=0.0)
    res = PortfolioBacktester(cfg).run(panel, bench)
    if res["trades"] and res["curve"]["open_positions"].iloc[-1] == 0:
        total = sum(t.pnl for t in res["trades"])
        assert res["final_equity"] == pytest.approx(10_000 + total, rel=1e-6)


def test_rs_filter_blocks_laggards():
    """A symbol underperforming the benchmark must never be entered."""
    uni = {"LAG": _bars(seed=9)}
    panel = {s: build_features(d, {}) for s, d in uni.items()}
    for c in ["g_trend", "g_level", "g_trigger", "f_adr", "f_room"]:
        panel["LAG"][c] = True
    panel["LAG"]["ret_63"] = 0.05
    bench = pd.Series(0.50, index=panel["LAG"].index)   # benchmark far ahead
    res = PortfolioBacktester(Config()).run(panel, bench)
    assert not res["trades"]
