# Portfolio Backtester

An event-driven Python backtesting engine for evaluating rules-based equity strategies at the portfolio level, with capital constraints, concurrent position limits, and drawdown circuit breakers.

Most simple backtests evaluate one symbol at a time and effectively assume unlimited capital. This project instead models a single account with finite cash and a fixed number of position slots across a multi-symbol universe, so qualifying signals must compete for capital.

## Why I built it

I had a rules-based strategy and wanted to understand how it would behave under realistic portfolio constraints. Testing symbols independently produced results that were not always achievable in practice because a real account cannot take every signal at the same time.

The engine is therefore built around portfolio constraints as much as the trading signal itself. When more candidates qualify than there are available slots, the system ranks them and selects which positions to take.

## What it does

- **Event-driven bar loop** over daily OHLCV data across a multi-symbol universe
- **Position slot limits** that cap concurrent open positions
- **Relative-strength ranking** when candidates outnumber available slots
- **Portfolio-level circuit breakers** that halt new entries after a drawdown threshold is breached
- **Fixed-fractional position sizing** based on per-trade risk and stop distance
- **Cash accounting** with no implicit margin
- **Trade logging** with entry, exit, R-multiple, and holding-period data
- **Automated tests** for sizing, slot contention, circuit-breaker behavior, and cash constraints

## Tech stack

- Python
- pandas
- NumPy
- pytest
- YAML configuration

## Quick start

After cloning the repository:

```bash
cd portfolio-backtester
python -m pip install -r requirements.txt
python run.py --config configs/example.yaml
```

The example configuration is designed to run against bundled synthetic sample data so the project can be demonstrated without exposing private trading or brokerage data.

## Example configuration

```yaml
capital:
  starting_equity: 10000
  risk_per_trade: 0.01
  max_open_positions: 4
  allow_margin: false

circuit_breaker:
  max_drawdown: 0.15
  cooldown_bars: 10

ranking:
  method: relative_strength
  lookback: 20

universe:
  data_dir: data/sample
```

## Tests

Run the test suite with:

```bash
pytest
```

The current suite contains 15 tests covering areas that are especially easy to get wrong in a portfolio backtester:

- position-size calculations and boundary conditions
- slot contention when qualifying candidates exceed available positions
- circuit-breaker activation and cooldown behavior
- no-margin enforcement when an order would exceed available cash

## Results and validation

The repository uses synthetic sample data for demonstration rather than publishing personal brokerage data or real account performance.

Full-universe validation is still in progress, so this README does not present incomplete or potentially misleading performance statistics. Future validation work will include gate-by-gate diagnostics, walk-forward testing, and parameter-sensitivity analysis.

## Known limitations

- **Selective entry logic:** the current trigger can fire on a very small fraction of bars, which may limit sample size.
- **Rule interaction:** some filter combinations can become overly restrictive and require further refinement.
- **Optimistic fills:** the current model does not fully account for slippage, spreads, partial fills, or gap behavior.
- **Survivorship bias:** a fixed historical symbol universe may exclude delisted securities.
- **Daily bars only:** intraday sequencing is not available when both a stop and target are touched within the same bar.
- **Validation is ongoing:** broader testing across the full multi-symbol dataset is not yet complete.

## Roadmap

- [ ] Complete full-universe funnel diagnostics
- [ ] Add slippage and spread modeling
- [ ] Add walk-forward validation
- [ ] Run parameter-sensitivity sweeps
- [ ] Add richer performance reports and visualizations

## Disclaimer

This project is a research and educational tool for studying strategy mechanics. It is not financial advice, and backtested results do not guarantee future performance.

## License

MIT
