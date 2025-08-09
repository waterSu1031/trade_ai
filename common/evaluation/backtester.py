from typing import Dict, Any, Optional, List, Union, Tuple, Callable
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class Trade:
    """개별 거래 정보"""
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    position_size: float
    side: str  # 'long' or 'short'
    symbol: str
    entry_reason: Optional[str] = None
    exit_reason: Optional[str] = None
    
    @property
    def is_open(self) -> bool:
        """조건을 확인하고 불린 값을 반환"""
        return self.exit_time is None
    
    @property
    def pnl(self) -> float:
        """pnl 함수"""
        if self.is_open:
            return 0.0
        
        if self.side == 'long':
            return (self.exit_price - self.entry_price) * self.position_size
        else:
            return (self.entry_price - self.exit_price) * self.position_size
    
    @property
    def return_pct(self) -> float:
        """return_pct 함수"""
        if self.is_open:
            return 0.0
            
        if self.side == 'long':
            return (self.exit_price - self.entry_price) / self.entry_price * 100
        else:
            return (self.entry_price - self.exit_price) / self.entry_price * 100


class BacktestEngine(ABC):
    """백테스팅 엔진 추상 클래스"""
    
    def __init__(self, 
        """내부 헬퍼 메서드"""
                 initial_capital: float = 100000,
                 commission: float = 0.001,
                 slippage: float = 0.0001):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        
        self.reset()
        
    def reset(self):
        """백테스트 상태 초기화"""
        self.capital = self.initial_capital
        self.positions = {}  # symbol -> position_size
        self.trades = []
        self.equity_curve = []
        self.current_time = None
        
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """거래 신호 생성"""
        pass
    
    @abstractmethod
    def position_sizing(self, signal: float, current_price: float) -> float:
        """포지션 크기 결정"""
        pass
    
    def run(self, data: pd.DataFrame) -> Dict[str, Any]:
        """백테스트 실행"""
        self.reset()
        
        # 신호 생성
        signals = self.generate_signals(data)
        
        # 시뮬레이션
        for idx in range(len(data)):
            self.current_time = data.index[idx]
            current_data = data.iloc[idx]
            current_signal = signals.iloc[idx] if idx < len(signals) else 0
            
            # 포지션 업데이트
            self._update_positions(current_data, current_signal)
            
            # 자산 가치 기록
            self._record_equity(current_data)
            
        # 열린 포지션 청산
        self._close_all_positions(data.iloc[-1])
        
        # 결과 계산
        return self._calculate_results()
    
    def _update_positions(self, current_data: pd.Series, signal: Union[float, Dict]):
        """포지션 업데이트"""
        # 단일 심볼 또는 다중 심볼 처리
        if isinstance(signal, dict):
            for symbol, sig in signal.items():
                self._process_signal(symbol, sig, current_data)
        else:
            # 기본 심볼 사용
            symbol = current_data.get('symbol', 'default')
            self._process_signal(symbol, signal, current_data)
    
    def _process_signal(self, symbol: str, signal: float, current_data: pd.Series):
        """신호 처리 및 거래 실행"""
        current_price = current_data.get('Close', current_data.get('close', 0))
        if current_price <= 0:
            return
            
        current_position = self.positions.get(symbol, 0)
        
        # 포지션 크기 계산
        target_position = self.position_sizing(signal, current_price)
        
        # 포지션 변경이 필요한 경우
        if target_position != current_position:
            # 기존 포지션 청산
            if current_position != 0:
                self._close_position(symbol, current_price, 'signal_change')
                
            # 새 포지션 진입
            if target_position != 0:
                self._open_position(symbol, target_position, current_price, 'signal')
    
    def _open_position(self, symbol: str, size: float, price: float, reason: str = None):
        """포지션 진입"""
        # 슬리피지 적용
        if size > 0:
            entry_price = price * (1 + self.slippage)
        else:
            entry_price = price * (1 - self.slippage)
            
        # 수수료 계산
        cost = abs(size * entry_price * self.commission)
        
        # 자본 확인
        required_capital = abs(size * entry_price) + cost
        if required_capital > self.capital:
            logging.warning(f"Insufficient capital for trade: {required_capital} > {self.capital}")
            return
            
        # 거래 실행
        self.capital -= required_capital
        self.positions[symbol] = size
        
        # 거래 기록
        trade = Trade(
            entry_time=self.current_time,
            exit_time=None,
            entry_price=entry_price,
            exit_price=None,
            position_size=abs(size),
            side='long' if size > 0 else 'short',
            symbol=symbol,
            entry_reason=reason
        )
        self.trades.append(trade)
    
    def _close_position(self, symbol: str, price: float, reason: str = None):
        """포지션 청산"""
        position = self.positions.get(symbol, 0)
        if position == 0:
            return
            
        # 슬리피지 적용
        if position > 0:
            exit_price = price * (1 - self.slippage)
        else:
            exit_price = price * (1 + self.slippage)
            
        # 수수료 계산
        cost = abs(position * exit_price * self.commission)
        
        # 자본 업데이트
        self.capital += abs(position * exit_price) - cost
        
        # 포지션 제거
        del self.positions[symbol]
        
        # 거래 기록 업데이트
        for trade in reversed(self.trades):
            if trade.symbol == symbol and trade.is_open:
                trade.exit_time = self.current_time
                trade.exit_price = exit_price
                trade.exit_reason = reason
                break
    
    def _close_all_positions(self, last_data: pd.Series):
        """모든 포지션 청산"""
        for symbol in list(self.positions.keys()):
            price = last_data.get('Close', last_data.get('close', 0))
            self._close_position(symbol, price, 'backtest_end')
    
    def _record_equity(self, current_data: pd.Series):
        """자산 가치 기록"""
        # 현재 포지션 가치 계산
        positions_value = 0
        for symbol, size in self.positions.items():
            price = current_data.get('Close', current_data.get('close', 0))
            positions_value += abs(size * price)
            
        total_equity = self.capital + positions_value
        
        self.equity_curve.append({
            'time': self.current_time,
            'equity': total_equity,
            'cash': self.capital,
            'positions_value': positions_value
        })
    
    def _calculate_results(self) -> Dict[str, Any]:
        """백테스트 결과 계산"""
        # 수익률 계산
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('time', inplace=True)
        
        returns = equity_df['equity'].pct_change().dropna()
        
        # 거래 통계
        closed_trades = [t for t in self.trades if not t.is_open]
        
        if len(closed_trades) == 0:
            return {
                'total_return': 0,
                'num_trades': 0,
                'win_rate': 0,
                'avg_trade': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'equity_curve': equity_df
            }
        
        wins = [t for t in closed_trades if t.pnl > 0]
        losses = [t for t in closed_trades if t.pnl < 0]
        
        # 메트릭 계산
        from .metrics import TradingMetrics
        
        trading_metrics = TradingMetrics.calculate_all_metrics(returns.values)
        
        results = {
            'total_return': (equity_df['equity'].iloc[-1] / self.initial_capital - 1) * 100,
            'num_trades': len(closed_trades),
            'win_rate': len(wins) / len(closed_trades) * 100 if closed_trades else 0,
            'avg_trade': np.mean([t.pnl for t in closed_trades]),
            'avg_win': np.mean([t.pnl for t in wins]) if wins else 0,
            'avg_loss': np.mean([t.pnl for t in losses]) if losses else 0,
            'best_trade': max([t.pnl for t in closed_trades]),
            'worst_trade': min([t.pnl for t in closed_trades]),
            'equity_curve': equity_df,
            'trades': self.trades,
            **trading_metrics
        }
        
        return results


class SimpleBacktester(BacktestEngine):
    """간단한 백테스터 구현"""
    
    def __init__(self, 
                 strategy_func: Callable,
                 position_size_func: Optional[Callable] = None,
                 **kwargs):
        """
        Args:
            strategy_func: 신호 생성 함수 (data -> signals)
            position_size_func: 포지션 크기 함수 (signal, price -> size)
        """
        super().__init__(**kwargs)
        self.strategy_func = strategy_func
        self.position_size_func = position_size_func or self._default_position_sizing
        
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """전략 함수를 통한 신호 생성"""
        return self.strategy_func(data)
    
    def position_sizing(self, signal: float, current_price: float) -> float:
        """포지션 크기 결정"""
        return self.position_size_func(signal, current_price, self.capital)
    
    def _default_position_sizing(self, signal: float, price: float, capital: float) -> float:
        """기본 포지션 크기 함수"""
        if signal == 0:
            return 0
        
        # 자본의 10% 사용
        position_value = capital * 0.1
        position_size = position_value / price
        
        return position_size if signal > 0 else -position_size


class VectorizedBacktester:
    """벡터화된 백테스터 (빠른 실행)"""
    
    def __init__(self, data: pd.DataFrame):
        """내부 헬퍼 메서드"""
        self.data = data
        self.results = None
        
    def run_strategy(self, signals: pd.Series, 
                    initial_capital: float = 100000,
                    position_size: float = 1.0,
                    commission: float = 0.001) -> Dict[str, Any]:
        """벡터화된 백테스트 실행"""
        # 포지션 계산
        positions = signals * position_size
        
        # 수익률 계산
        returns = self.data['Close'].pct_change()
        strategy_returns = positions.shift(1) * returns
        
        # 거래 비용
        trades = positions.diff().abs()
        costs = trades * commission
        
        # 순수익률
        net_returns = strategy_returns - costs
        
        # 누적 수익률
        cumulative_returns = (1 + net_returns).cumprod()
        equity = initial_capital * cumulative_returns
        
        # 메트릭 계산
        from .metrics import TradingMetrics
        
        clean_returns = net_returns.dropna()
        if len(clean_returns) > 0:
            metrics = TradingMetrics.calculate_all_metrics(clean_returns.values)
        else:
            metrics = {}
        
        self.results = {
            'equity': equity,
            'returns': net_returns,
            'positions': positions,
            'trades': trades.sum(),
            'total_return': (equity.iloc[-1] / initial_capital - 1) * 100,
            **metrics
        }
        
        return self.results
    
    def plot_results(self):
        """결과 시각화"""
        if self.results is None:
            raise ValueError("Run backtest first")
            
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # 자산 곡선
        axes[0].plot(self.results['equity'])
        axes[0].set_title('Equity Curve')
        axes[0].set_ylabel('Equity')
        
        # 수익률
        axes[1].plot(self.results['returns'].cumsum() * 100)
        axes[1].set_title('Cumulative Returns')
        axes[1].set_ylabel('Returns (%)')
        
        # 포지션
        axes[2].plot(self.results['positions'])
        axes[2].set_title('Positions')
        axes[2].set_ylabel('Position Size')
        axes[2].set_xlabel('Date')
        
        plt.tight_layout()
        return fig


class WalkForwardAnalysis:
    """Walk-Forward 분석"""
    
    def __init__(self, 
        """내부 헬퍼 메서드"""
                 backtester: BacktestEngine,
                 optimization_func: Callable,
                 in_sample_periods: int,
                 out_sample_periods: int):
        self.backtester = backtester
        self.optimization_func = optimization_func
        self.in_sample_periods = in_sample_periods
        self.out_sample_periods = out_sample_periods
        self.results = []
        
    def run(self, data: pd.DataFrame) -> List[Dict[str, Any]]:
        """Walk-Forward 분석 실행"""
        total_periods = len(data)
        
        start_idx = 0
        while start_idx + self.in_sample_periods + self.out_sample_periods <= total_periods:
            # In-sample 데이터
            in_sample_end = start_idx + self.in_sample_periods
            in_sample_data = data.iloc[start_idx:in_sample_end]
            
            # 최적화
            best_params = self.optimization_func(in_sample_data, self.backtester)
            
            # Out-of-sample 테스트
            out_sample_start = in_sample_end
            out_sample_end = out_sample_start + self.out_sample_periods
            out_sample_data = data.iloc[out_sample_start:out_sample_end]
            
            # 백테스트 실행
            self.backtester.set_parameters(best_params)
            results = self.backtester.run(out_sample_data)
            
            self.results.append({
                'period': (out_sample_start, out_sample_end),
                'params': best_params,
                'results': results
            })
            
            # 다음 윈도우로 이동
            start_idx += self.out_sample_periods
            
        return self.results