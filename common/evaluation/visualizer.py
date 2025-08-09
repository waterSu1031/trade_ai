from typing import Dict, Any, Optional, List, Union, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


class Visualizer:
    """시각화 기본 클래스"""
    
    def __init__(self, style: str = 'seaborn'):
        """내부 헬퍼 메서드"""
        plt.style.use(style)
        self.default_figsize = (12, 6)
        self.color_palette = sns.color_palette("husl", 8)
        
    def plot_time_series(self, 
                        data: pd.DataFrame,
                        columns: Optional[List[str]] = None,
                        title: str = "Time Series Plot",
                        figsize: Optional[Tuple[int, int]] = None) -> Figure:
        """시계열 데이터 플롯"""
        figsize = figsize or self.default_figsize
        fig, ax = plt.subplots(figsize=figsize)
        
        if columns is None:
            columns = data.columns
            
        for i, col in enumerate(columns):
            if col in data.columns:
                ax.plot(data.index, data[col], 
                       label=col, color=self.color_palette[i % len(self.color_palette)])
                
        ax.set_title(title)
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_predictions(self,
                        y_true: np.ndarray,
                        y_pred: np.ndarray,
                        dates: Optional[pd.DatetimeIndex] = None,
                        title: str = "Predictions vs Actual") -> Figure:
        """예측값 vs 실제값 플롯"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # 시계열 플롯
        x = dates if dates is not None else np.arange(len(y_true))
        ax1.plot(x, y_true, label='Actual', color='blue', alpha=0.7)
        ax1.plot(x, y_pred, label='Predicted', color='red', alpha=0.7)
        ax1.set_title(title)
        ax1.set_ylabel('Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 산점도
        ax2.scatter(y_true, y_pred, alpha=0.5)
        ax2.plot([y_true.min(), y_true.max()], 
                [y_true.min(), y_true.max()], 
                'r--', lw=2)
        ax2.set_xlabel('Actual')
        ax2.set_ylabel('Predicted')
        ax2.set_title('Actual vs Predicted')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_residuals(self,
                      residuals: np.ndarray,
                      dates: Optional[pd.DatetimeIndex] = None) -> Figure:
        """잔차 분석 플롯"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 잔차 시계열
        x = dates if dates is not None else np.arange(len(residuals))
        axes[0, 0].plot(x, residuals)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_title('Residuals over Time')
        axes[0, 0].set_ylabel('Residuals')
        
        # 히스토그램
        axes[0, 1].hist(residuals, bins=30, edgecolor='black')
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        
        # Q-Q 플롯
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        
        # ACF 플롯
        from statsmodels.graphics.tsaplots import plot_acf
        plot_acf(residuals, lags=40, ax=axes[1, 1])
        axes[1, 1].set_title('Autocorrelation')
        
        plt.tight_layout()
        return fig


class TradingVisualizer(Visualizer):
    """트레이딩 전용 시각화"""
    
    def plot_candlestick(self,
                        data: pd.DataFrame,
                        volume: bool = True,
                        indicators: Optional[Dict[str, pd.Series]] = None) -> go.Figure:
        """캔들스틱 차트 (인터랙티브)"""
        # 서브플롯 생성
        rows = 2 if volume else 1
        row_heights = [0.7, 0.3] if volume else [1.0]
        
        fig = make_subplots(
            rows=rows, cols=1, 
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=row_heights
        )
        
        # 캔들스틱
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='OHLC'
            ),
            row=1, col=1
        )
        
        # 지표 추가
        if indicators:
            for name, values in indicators.items():
                fig.add_trace(
                    go.Scatter(x=data.index, y=values, name=name),
                    row=1, col=1
                )
        
        # 거래량
        if volume and 'Volume' in data.columns:
            fig.add_trace(
                go.Bar(x=data.index, y=data['Volume'], name='Volume'),
                row=2, col=1
            )
            
        # 레이아웃 설정
        fig.update_layout(
            title='Price Chart',
            yaxis_title='Price',
            xaxis_rangeslider_visible=False,
            height=600
        )
        
        if volume:
            fig.update_yaxes(title_text="Volume", row=2, col=1)
            
        return fig
    
    def plot_equity_curve(self,
                         equity: pd.Series,
                         drawdown: Optional[pd.Series] = None,
                         trades: Optional[List[Any]] = None) -> Figure:
        """자산 곡선 플롯"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), 
                                gridspec_kw={'height_ratios': [3, 1]})
        
        # 자산 곡선
        axes[0].plot(equity.index, equity.values, label='Equity', color='blue')
        axes[0].fill_between(equity.index, equity.values, alpha=0.3)
        axes[0].set_title('Equity Curve')
        axes[0].set_ylabel('Equity')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 거래 표시
        if trades:
            for trade in trades:
                if hasattr(trade, 'entry_time') and hasattr(trade, 'exit_time'):
                    color = 'green' if trade.pnl > 0 else 'red'
                    axes[0].axvspan(trade.entry_time, trade.exit_time, 
                                   alpha=0.2, color=color)
        
        # 낙폭
        if drawdown is not None:
            axes[1].fill_between(drawdown.index, drawdown.values, 
                               color='red', alpha=0.3)
            axes[1].plot(drawdown.index, drawdown.values, color='red')
            axes[1].set_title('Drawdown')
            axes[1].set_ylabel('Drawdown %')
            axes[1].set_xlabel('Time')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_returns_analysis(self, returns: pd.Series) -> Figure:
        """수익률 분석 플롯"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 누적 수익률
        cumulative_returns = (1 + returns).cumprod() - 1
        axes[0, 0].plot(cumulative_returns.index, cumulative_returns.values)
        axes[0, 0].set_title('Cumulative Returns')
        axes[0, 0].set_ylabel('Cumulative Return')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 수익률 분포
        axes[0, 1].hist(returns.values, bins=50, edgecolor='black')
        axes[0, 1].axvline(x=0, color='red', linestyle='--')
        axes[0, 1].set_title('Returns Distribution')
        axes[0, 1].set_xlabel('Return')
        axes[0, 1].set_ylabel('Frequency')
        
        # 월별 수익률 히트맵
        monthly_returns = returns.resample('M').sum()
        monthly_pivot = monthly_returns.groupby([monthly_returns.index.year, 
                                                monthly_returns.index.month]).sum()
        monthly_pivot = monthly_pivot.unstack()
        
        if not monthly_pivot.empty:
            sns.heatmap(monthly_pivot, annot=True, fmt='.2%', 
                       cmap='RdYlGn', center=0, ax=axes[1, 0])
            axes[1, 0].set_title('Monthly Returns Heatmap')
            axes[1, 0].set_xlabel('Month')
            axes[1, 0].set_ylabel('Year')
        
        # 롤링 샤프 비율
        rolling_sharpe = returns.rolling(252).mean() / returns.rolling(252).std() * np.sqrt(252)
        axes[1, 1].plot(rolling_sharpe.index, rolling_sharpe.values)
        axes[1, 1].axhline(y=0, color='red', linestyle='--')
        axes[1, 1].set_title('Rolling Sharpe Ratio (252 days)')
        axes[1, 1].set_ylabel('Sharpe Ratio')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


class ModelVisualizer(Visualizer):
    """모델 학습 시각화"""
    
    def plot_training_history(self, history: Dict[str, List[float]]) -> Figure:
        """학습 이력 플롯"""
        n_metrics = len(history)
        fig, axes = plt.subplots(n_metrics, 1, figsize=(10, 4 * n_metrics))
        
        if n_metrics == 1:
            axes = [axes]
            
        for i, (metric, values) in enumerate(history.items()):
            axes[i].plot(values)
            axes[i].set_title(f'{metric.capitalize()} History')
            axes[i].set_xlabel('Epoch')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].grid(True, alpha=0.3)
            
            # 최고/최저 포인트 표시
            if 'loss' in metric or 'error' in metric:
                best_idx = np.argmin(values)
            else:
                best_idx = np.argmax(values)
                
            axes[i].axvline(x=best_idx, color='red', linestyle='--', alpha=0.5)
            axes[i].annotate(f'Best: {values[best_idx]:.4f}', 
                           xy=(best_idx, values[best_idx]),
                           xytext=(best_idx + 5, values[best_idx]))
            
        plt.tight_layout()
        return fig
    
    def plot_feature_importance(self,
                              feature_names: List[str],
                              importance_scores: np.ndarray,
                              top_n: int = 20) -> Figure:
        """특징 중요도 플롯"""
        # 상위 N개 특징 선택
        indices = np.argsort(importance_scores)[-top_n:]
        top_features = [feature_names[i] for i in indices]
        top_scores = importance_scores[indices]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_scores)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features)
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_n} Feature Importance')
        ax.grid(True, axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrix(self,
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            labels: Optional[List[str]] = None) -> Figure:
        """혼동 행렬 플롯"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title('Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        
        plt.tight_layout()
        return fig
    
    def plot_learning_curves(self,
                           train_scores: List[float],
                           val_scores: List[float],
                           metric_name: str = "Score") -> Figure:
        """학습 곡선 플롯"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(train_scores) + 1)
        
        ax.plot(epochs, train_scores, 'b-', label='Training')
        ax.plot(epochs, val_scores, 'r-', label='Validation')
        
        ax.fill_between(epochs, train_scores, val_scores, alpha=0.2)
        
        ax.set_title('Learning Curves')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric_name)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 오버피팅 영역 표시
        if len(train_scores) > 10:
            overfitting_start = None
            for i in range(10, len(train_scores)):
                if train_scores[i] < val_scores[i] * 0.95:  # 5% 차이
                    overfitting_start = i
                    break
                    
            if overfitting_start:
                ax.axvspan(overfitting_start, len(train_scores), 
                          alpha=0.2, color='red', label='Overfitting')
                
        plt.tight_layout()
        return fig