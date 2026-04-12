"""
Backtesting framework for trading strategies.
Event-driven backtesting with historical data replay.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from dataclasses import dataclass
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from strategies.momentum_strategy import MomentumStrategy, Signal
from strategies.portfolio import Portfolio
from strategies.risk_manager import RiskManager, RiskLimits
from ml.models import PriceLSTM
import torch
from typing import Tuple


@dataclass
class BacktestConfig:
    """Backtesting configuration."""
    initial_capital: float = 100000.0
    fee_rate: float = 0.0004      # 0.04% taker fee (Binance default)
    slippage_pct: float = 0.0002  # One-way slippage per trade as fraction of price
    position_size_pct: float = 0.3
    use_risk_manager: bool = True
    use_ml_model: bool = False
    stop_loss_pct: float = 0.025
    max_drawdown_pct: float = 0.12


class Backtester:
    """
    Event-driven backtester for trading strategies.
    """
    
    def __init__(
        self,
        strategy: MomentumStrategy,
        config: Optional[BacktestConfig] = None
    ):
        """
        Initialize backtester.
        
        Args:
            strategy: Trading strategy to backtest
            config: Backtesting configuration
        """
        self.strategy = strategy
        self.config = config or BacktestConfig()
        
        # Initialize components
        self.portfolio = Portfolio(
            initial_capital=self.config.initial_capital,
            fee_rate=self.config.fee_rate
        )
        
        if self.config.use_risk_manager:
            self.risk_manager = RiskManager(
                RiskLimits(
                    max_position_pct=self.config.position_size_pct,
                    stop_loss_pct=self.config.stop_loss_pct,
                    max_drawdown_pct=self.config.max_drawdown_pct,
                )
            )
        else:
            self.risk_manager = None
        
        self.ml_model = None
        self.ml_feature_names: List[str] = []
        self.ml_lookback: int = 30
        self.trades_executed = 0
        # Maps symbol -> (stop_price, target_price) for open positions
        self._open_targets: Dict[str, Tuple[float, float]] = {}

    def set_ml_model(self, model, feature_names: List[str], lookback: int = 30):
        """
        Attach a trained ML model for use during backtest.

        Args:
            model: Trained model with a ``predict(X)`` method (EnsembleModel, PriceLSTM, …)
            feature_names: Feature columns to feed to the model (same order as training)
            lookback: Sequence length the model was trained with
        """
        self.ml_model = model
        self.ml_feature_names = feature_names
        self.ml_lookback = lookback

    def load_ml_model(self, model_path: str, input_size: int, device: str = 'cpu'):
        """Load trained ML model for predictions."""
        self.ml_model = PriceLSTM(input_size=input_size)
        self.ml_model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.ml_model.eval()
        self.ml_model.to(device)
    
    def run(
        self,
        df: pd.DataFrame,
        symbol: str = 'BTC'
    ) -> Dict:
        """
        Run backtest on historical data.
        
        Args:
            df: DataFrame with OHLCV data and features
            symbol: Trading symbol
            
        Returns:
            Dictionary with backtest results
        """
        print(f"Starting backtest with {len(df)} bars...")
        print(f"Initial capital: ${self.config.initial_capital:,.2f}")
        print()
        
        # Generate ML predictions if a model has been attached
        ml_predictions = None
        if self.ml_model is not None:
            print("Generating ML predictions...")
            ml_predictions = self._generate_ml_predictions(df)
        
        # Generate signals
        print("Generating trading signals...")
        signals = self.strategy.generate_signals_batch(df, ml_predictions)
        
        # Record the initial portfolio state before any trades
        self.portfolio.update_prices({}, df.index[0])

        # Execute trades
        print("Executing trades...")
        for i, (idx, row) in enumerate(df.iterrows()):
            signal = signals[i]
            current_price = row['close']

            # Check stop-loss / take-profit before processing any new signal
            self._check_exit_conditions(symbol, current_price, idx)

            # Check risk limits if using risk manager
            if self.risk_manager:
                current_equity = self.portfolio.cash + sum(
                    pos.market_value for pos in self.portfolio.positions.values()
                )

                # Check drawdown — returns False if limit exceeded
                if not self.risk_manager.check_drawdown(
                    current_equity, self.config.initial_capital
                ):
                    print(f"  Drawdown limit exceeded at {idx}")
                    self.portfolio.update_prices({symbol: current_price}, idx)
                    continue

                # Check daily loss
                if not self.risk_manager.check_daily_loss(current_equity):
                    print(f"  Daily loss limit exceeded at {idx}")
                    self.portfolio.update_prices({symbol: current_price}, idx)
                    continue

            # Execute signal
            if signal.signal != Signal.HOLD:
                self._execute_signal(signal, symbol, current_price, idx)

            # Always record equity state at end of each bar (after any trades)
            self.portfolio.update_prices({symbol: current_price}, idx)
        
        # Final update
        final_price = df.iloc[-1]['close']
        self.portfolio.update_prices({symbol: final_price}, df.index[-1])
        
        # Get results
        results = self._generate_results(df)
        return results
    
    def _check_exit_conditions(
        self,
        symbol: str,
        current_price: float,
        timestamp: pd.Timestamp
    ):
        """
        Check stop-loss and take-profit levels for open positions and close
        them if triggered.  Called at the top of every bar before new signal
        processing so losers are cut and winners are locked before the next
        signal is evaluated.
        """
        pos = self.portfolio.get_position(symbol)
        if pos is None or pos.is_flat():
            return

        closed = False

        # ---- Stop-loss check (uses RiskManager configured stop_loss_pct) ----
        if self.risk_manager and self.risk_manager.check_stop_loss(
            pos.entry_price, current_price, is_long=pos.is_long()
        ):
            fill_price = current_price * (1 - self.config.slippage_pct)
            self.portfolio.execute_trade(symbol, -pos.quantity, fill_price, timestamp)
            self.trades_executed += 1
            self._open_targets.pop(symbol, None)
            closed = True

        # ---- Take-profit check (uses target_price stored at entry) ----
        if not closed and symbol in self._open_targets:
            _, target_price = self._open_targets[symbol]
            if target_price is not None and pos.is_long() and current_price >= target_price:
                fill_price = current_price * (1 - self.config.slippage_pct)
                self.portfolio.execute_trade(symbol, -pos.quantity, fill_price, timestamp)
                self.trades_executed += 1
                self._open_targets.pop(symbol, None)

    def _execute_signal(
        self,
        signal,
        symbol: str,
        price: float,
        timestamp: pd.Timestamp
    ):
        """Execute a trading signal with slippage applied to fill price."""
        current_equity = self.portfolio.cash + sum(
            pos.market_value for pos in self.portfolio.positions.values()
        )

        current_pos = self.portfolio.get_position(symbol)
        current_pos_value = current_pos.market_value if current_pos else 0.0

        if signal.signal == Signal.BUY:
            # Slippage: buyer pays slightly more than mid
            fill_price = price * (1 + self.config.slippage_pct)

            target_value = current_equity * self.config.position_size_pct

            if self.risk_manager:
                target_qty = target_value / fill_price
                target_qty = self.risk_manager.calculate_position_size(
                    target_qty, current_equity, fill_price
                )
                target_value = target_qty * fill_price

            if current_pos_value < target_value:
                quantity = (target_value - current_pos_value) / fill_price

                # Check if we have enough cash (fee applied on fill price)
                cost = quantity * fill_price * (1 + self.config.fee_rate)
                if cost <= self.portfolio.cash:
                    self.portfolio.execute_trade(symbol, quantity, fill_price, timestamp)
                    self.trades_executed += 1
                    # Store stop/target for this position so _check_exit_conditions can use them
                    if signal.stop_loss is not None or signal.target_price is not None:
                        self._open_targets[symbol] = (signal.stop_loss, signal.target_price)

        elif signal.signal == Signal.SELL:
            # Slippage: seller receives slightly less than mid
            fill_price = price * (1 - self.config.slippage_pct)

            if current_pos and current_pos.quantity > 0:
                self.portfolio.execute_trade(symbol, -current_pos.quantity, fill_price, timestamp)
                self.trades_executed += 1
                self._open_targets.pop(symbol, None)
    
    def _generate_ml_predictions(self, df: pd.DataFrame) -> np.ndarray:
        """
        Run inference through the attached ML model for every bar in df.

        Returns an array of shape (len(df),) with up-probability [0, 1].
        The first ``lookback`` bars are filled with 0.5 (neutral) because
        there is insufficient history to build a sequence.
        """
        feature_cols = [c for c in self.ml_feature_names if c in df.columns]
        if not feature_cols:
            # Fall back to neutral if feature names don't match
            return np.full(len(df), 0.5)

        features = df[feature_cols].values  # (T, F)
        n = len(features)
        lb = self.ml_lookback

        if n <= lb:
            return np.full(n, 0.5)

        # Build sequences for every bar starting from index lb
        sequences = np.stack([features[i - lb:i] for i in range(lb, n)])  # (n-lb, lb, F)

        raw_preds = self.ml_model.predict(sequences)  # (n-lb,) or (n-lb, 1)
        raw_preds = raw_preds.reshape(-1)

        # Pad first `lb` bars with neutral probability
        predictions = np.full(n, 0.5)
        predictions[lb:] = raw_preds
        return predictions
    
    def _generate_results(self, df: pd.DataFrame) -> Dict:
        """Generate backtest results."""
        equity_curve = self.portfolio.get_equity_curve()
        trades = self.portfolio.get_trade_history()
        summary = self.portfolio.get_summary()
        
        # Calculate returns
        if not equity_curve.empty:
            returns = equity_curve['equity'].pct_change().dropna()
        else:
            returns = pd.Series()
        
        results = {
            'summary': summary,
            'equity_curve': equity_curve,
            'trades': trades,
            'returns': returns,
            'num_signals': len(self.strategy.signals),
            'trades_executed': self.trades_executed,
            'signal_stats': self.strategy.get_signal_statistics()
        }
        
        return results


# Example usage
if __name__ == "__main__":
    from data.fetcher import BinanceDataFetcher
    from ml.features import FeatureEngineer
    
    print("Fetching data...")
    fetcher = BinanceDataFetcher("BTCUSDT")
    df = fetcher.fetch_klines(interval="1m", limit=1000)
    
    if not df.empty:
        print("Creating features...")
        engineer = FeatureEngineer()
        df_features = engineer.create_all_features(df)
        
        print("\nInitializing backtest...")
        strategy = MomentumStrategy(
            ml_threshold=0.55,
            momentum_threshold=0.0005,
            volume_threshold=1.2
        )
        
        config = BacktestConfig(
            initial_capital=100000,
            fee_rate=0.001,
            position_size_pct=0.3,
            use_risk_manager=True
        )
        
        backtester = Backtester(strategy, config)
        
        print("\nRunning backtest...")
        results = backtester.run(df_features, symbol='BTC')
        
        print("\n" + "="*50)
        print("BACKTEST RESULTS")
        print("="*50)
        
        summary = results['summary']
        print(f"\nPortfolio Performance:")
        print(f"  Initial Capital: ${summary['initial_capital']:,.2f}")
        print(f"  Final Value: ${summary['current_value']:,.2f}")
        print(f"  Total Return: {summary['total_return_pct']:.2f}%")
        print(f"  Total PnL: ${summary['total_pnl']:,.2f}")
        print(f"  Realized PnL: ${summary['realized_pnl']:,.2f}")
        print(f"  Unrealized PnL: ${summary['unrealized_pnl']:,.2f}")
        
        print(f"\nTrading Activity:")
        print(f"  Total Signals: {results['num_signals']}")
        print(f"  Trades Executed: {results['trades_executed']}")
        print(f"  Total Fees: ${summary['total_fees']:,.2f}")
        
        signal_stats = results['signal_stats']
        print(f"\nSignal Distribution:")
        print(f"  BUY: {signal_stats['buy_signals']} ({signal_stats['buy_pct']:.1f}%)")
        print(f"  SELL: {signal_stats['sell_signals']} ({signal_stats['sell_pct']:.1f}%)")
        print(f"  HOLD: {signal_stats['hold_signals']} ({signal_stats['hold_pct']:.1f}%)")
        
        if not results['trades'].empty:
            trades = results['trades']
            winning_trades = trades[trades['pnl'] > 0]
            losing_trades = trades[trades['pnl'] < 0]
            
            print(f"\nTrade Statistics:")
            print(f"  Winning Trades: {len(winning_trades)}")
            print(f"  Losing Trades: {len(losing_trades)}")
            if len(trades) > 0:
                win_rate = len(winning_trades) / len(trades) * 100
                print(f"  Win Rate: {win_rate:.1f}%")
            
            if len(winning_trades) > 0:
                print(f"  Avg Win: ${winning_trades['pnl'].mean():,.2f}")
            if len(losing_trades) > 0:
                print(f"  Avg Loss: ${losing_trades['pnl'].mean():,.2f}")