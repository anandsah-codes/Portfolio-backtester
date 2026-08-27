# portfolio-backtester

An event-driven backtesting engine for swing-trading strategies across a
multi-asset universe. Positions compete for a limited number of slots against
one shared equity balance, with account-level circuit breakers and
relative-strength ranking deciding what actually gets traded.

## Why I built it

Single-symbol backtesters answer the wrong question. They tell you what a
strategy would have returned on one ticker in isolation, which is not a
position anyone can hold. The question that matters is: when nine setups fire
on the same day and you have five slots, which four do you skip — and what did
skipping them cost?

That requires modeling the portfolio, not the signal. Capital is finite, risk
budgets are shared, and a drawdown in one position constrains every other one.
This engine exists to measure that.

## What it does

- **Shared-equity portfolio simulation** across an arbitrary symbol universe
- **Slot-constrained entry** — concurrent position limit doubles as a cap on total open risk
- **Relative-strength ranking** (63-day return vs. benchmark) resolves competition for slots
- **Three-tier circuit breakers** — daily, weekly, and monthly loss limits on realized P&L
- **Causal indicator library** — every value at bar *i* uses only bars ≤ *i*, enforced by tests
- **Funnel diagnostics** — shows exactly which filter eliminates candidates, and at what rate
- **Bootstrap resampling** — 2,000 resampled trade sequences to show the distribution of outcomes rather than the single path history happened to produce

## Quick start

```bash
git clone https://github.com/[you]/portfolio-backtester.git
cd portfolio-backtester
pip install -r requirements.txt

python run_portfolio.py --synthetic --diagnose        # runs on generated data
python run_portfolio.py --data data/csv --bench SPY --diagnose
pytest -q
```

The `--synthetic` mode needs no data files — it generates trending random walks
so the pipeline is runnable immediately after clone. Any performance number it
produces is meaningless by construction, and the runner says so on every run.

For real data: one CSV per ticker, filename = symbol, columns
`Date, Open, High, Low, Close, Volume`. The benchmark symbol must be present in
the folder — it is the relative-strength reference.

## How it works

```
run_portfolio.py     CLI, CSV loader with column aliasing, synthetic generator, funnel
apex/signals.py      causal indicators (EMA/ATR/ADR) + gates and filters
apex/engine.py       Config, Position, Trade, PortfolioBacktester
apex/metrics.py      performance summary, console report, bootstrap resampling
tests/               15 correctness tests
conftest.py          puts the repo root on sys.path for test collection
```

### Execution model

Signals are computed on bar *i*'s close and filled at bar *i+1*'s open. Nothing
is ever filled on the bar that generated it. Within a bar the resolution order is:

1. Gap exits at the open — a gap through a stop fills at the open, never at the stop's unreachable price
2. New entries at the open, best-ranked first
3. Intraday stop / target
4. Time stop at the close

When a stop and a target are both touched on the same bar, the bar's internal
sequence is unknowable from OHLC data, so it resolves to the **stop**. Circuit
breakers block new entries only; open positions run to their own exits.

### Configurable rules

| Rule | Where |
|---|---|
| Fixed-fractional risk per trade, with compounding toggle | `engine._size` |
| Minimum share count (risk/share ≤ risk_pct / min_shares) | `engine._size` |
| Concurrent slot limit = max open risk | `Config.max_slots` |
| Entries-per-day cap | `Config.max_entries_per_day` |
| Minimum reward-to-risk target | `Config.min_rr` |
| Time stop in bars | `Config.max_hold_bars` |
| Daily / weekly / monthly breakers | `engine.run` step 6 |
| Overnight leverage ceiling | `engine.run` step 2 |
| Rank by 63-day RS vs. benchmark | `engine.run` step 7 |

The minimum-share rule is less obvious than the rest. Position size is
determined by stop width, not by choice, so a wide stop on a small account
produces a share count low enough that rounding alone swings realized risk by
±10%. Rejecting those trades is more honest than reporting a risk number the
account could not actually express.

## Results

The funnel diagnostic is the most useful output. On 40 generated symbols over
two years:

```
FUNNEL  (40 symbols, 20,800 bar-observations)
  trend gate       alone   5,171 (24.86%)   cumulative  5,171 (24.861%)
  level gate       alone   7,850 (37.74%)   cumulative  3,734 (17.952%)
  trigger gate     alone     138 ( 0.66%)   cumulative     37 (0.178%)
  ADR >= 3%        alone  20,040 (96.35%)   cumulative     37 (0.178%)
  room >= 3 ATR    alone  11,819 (56.82%)   cumulative      1 (0.005%)
```

Reading that table is the point of building it. The trigger gate cuts the
funnel by roughly 100x on its own, and the overhead-room filter takes what's
left from 37 candidates to 1. A strategy that produces one trade per 20,800
observations cannot be validated no matter how good its expectancy looks,
because the sample will never be large enough to distinguish skill from noise.

## Tests

```bash
pytest -q
```

15/15 passing. They cover the properties that make results meaningful rather
than the ones that are easy to assert:

- **Causality** — truncating future bars must not change any past indicator value (EMA, ATR)
- **No look-ahead in filters** — a spike in today's high must not alter today's overhead-room reading
- **Sizing** — exact share math, rejection of inverted stops, rejection of coarse granularity
- **Slot and entry limits** — never exceeded under conditions where every gate is forced open
- **Pessimistic fills** — gaps through stops fill at the open; same-bar stop/target resolves to the stop
- **Time stop** — verified against a monotonically rising fixture where no other exit can fire
- **Cash accounting** — final equity reconciles to initial capital plus the sum of trade P&L
- **Ranking** — a symbol underperforming the benchmark is never entered

The suite caught a real bug during development: NaN stop prices from the
indicator warmup window were passing through position sizing and crashing the
run. Both the sizing function and the candidate loop now guard against
non-finite values.

## Known limitations

- **The overhead-room filter contradicts the level gate.** The level gate wants
  price 0–1.5 ATR above a rising EMA20; the room filter wants ≥3 ATR of clear
  space to the prior 60-day high. A shallow pullback in a strong uptrend is by
  construction sitting just under recent highs, so it fails both at once. This
  is a genuine design conflict, not a bug — the fix is probably to cap the
  target at the prior high rather than reject the entry, converting a hard
  filter into an exit rule.
- **Long-only.** No short side.
- **Daily bars only.** No intraday resolution, so intrabar sequencing is
  assumed rather than observed.
- **No corporate-action handling.** Splits and dividends must be adjusted in
  the source data.
- **Slippage is a flat basis-point model.** It does not scale with position
  size or spread, which will understate cost in illiquid names.
- **Validated on generated data only.** The engine's correctness is tested; the
  strategy's edge is not established.

## License

MIT — see [LICENSE](LICENSE).
