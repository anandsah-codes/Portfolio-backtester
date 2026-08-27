Portfolio Backtester

An event-driven Python backtesting engine for evaluating systematic trading strategies with portfolio-level risk controls.

Why I built it

I wanted a way to test trading strategies more realistically than simple single-trade calculations. The project focuses on portfolio behavior, position limits, ranking logic, and risk controls across multiple securities.

What it does
Runs systematic strategy backtests across multiple assets
Applies portfolio-level position limits
Uses ranking logic to prioritize signals
Includes risk controls and circuit-breaker logic
Tracks portfolio performance over time
Includes automated tests for core functionality
Tech Stack
Python
pandas
NumPy
pytest
Quick Start
git clone https://github.com/anandsah-codes/portfolio-backtester.git
cd portfolio-backtester
pip install -r requirements.txt

Then run the project using the main script included in the repository.

Tests

Run:

pytest
Project Structure
portfolio-backtester/
├── src/
├── tests/
├── configs/
├── requirements.txt
└── README.md
Known Limitations
Results depend heavily on data quality and strategy assumptions
Backtests do not perfectly reproduce real-world execution conditions
Slippage, liquidity, and transaction-cost modeling may require further refinement
Disclaimer

This project is for educational and research purposes only and is not financial advice.
