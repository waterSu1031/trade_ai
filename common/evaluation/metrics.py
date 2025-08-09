from typing import Dict, Any, Optional, List, Union, Tuple
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    confusion_matrix, classification_report
)
from scipy import stats
import logging


class MetricsCalculator:
    """메트릭 계산을 위한 기본 클래스"""
    
    def __init__(self, task_type: str = 'regression'):
        """
        Args:
            task_type: 'regression', 'classification', 'time_series'
        """
        self.task_type = task_type
        self.metrics_history = []
        
    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 additional_metrics: Optional[List[str]] = None) -> Dict[str, float]:
        """메트릭 계산"""
        if self.task_type == 'regression':
            metrics = self._calculate_regression_metrics(y_true, y_pred)
        elif self.task_type == 'classification':
            metrics = self._calculate_classification_metrics(y_true, y_pred)
        elif self.task_type == 'time_series':
            metrics = self._calculate_time_series_metrics(y_true, y_pred)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
            
        # 추가 메트릭 계산
        if additional_metrics:
            for metric_name in additional_metrics:
                if hasattr(self, f'_calculate_{metric_name}'):
                    metric_func = getattr(self, f'_calculate_{metric_name}')
                    metrics[metric_name] = metric_func(y_true, y_pred)
                    
        self.metrics_history.append(metrics)
        return metrics
    
    def _calculate_regression_metrics(self, y_true: np.ndarray, 
                                    y_pred: np.ndarray) -> Dict[str, float]:
        """회귀 메트릭 계산"""
        return {
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred),
            'mape': self._calculate_mape(y_true, y_pred),
            'smape': self._calculate_smape(y_true, y_pred),
        }
    
    def _calculate_classification_metrics(self, y_true: np.ndarray, 
                                        y_pred: np.ndarray) -> Dict[str, float]:
        """분류 메트릭 계산"""
        # 확률값이면 클래스로 변환
        if y_pred.ndim == 2 and y_pred.shape[1] > 1:
            y_pred_class = np.argmax(y_pred, axis=1)
        else:
            y_pred_class = (y_pred > 0.5).astype(int).ravel()
            
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred_class),
        }
        
        # 다중 클래스 처리
        n_classes = len(np.unique(y_true))
        if n_classes == 2:
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred_class, average='binary'
            )
            metrics.update({
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
            })
            
            # AUC (이진 분류)
            if y_pred.ndim == 2:
                metrics['auc'] = roc_auc_score(y_true, y_pred[:, 1])
            elif y_pred.ndim == 1:
                metrics['auc'] = roc_auc_score(y_true, y_pred)
        else:
            # 다중 클래스
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred_class, average='weighted'
            )
            metrics.update({
                'precision_weighted': precision,
                'recall_weighted': recall,
                'f1_score_weighted': f1,
            })
            
        return metrics
    
    def _calculate_time_series_metrics(self, y_true: np.ndarray, 
                                     y_pred: np.ndarray) -> Dict[str, float]:
        """시계열 메트릭 계산"""
        base_metrics = self._calculate_regression_metrics(y_true, y_pred)
        
        # 시계열 특화 메트릭 추가
        ts_metrics = {
            'direction_accuracy': self._calculate_direction_accuracy(y_true, y_pred),
            'theil_u': self._calculate_theil_u(y_true, y_pred),
        }
        
        return {**base_metrics, **ts_metrics}
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Percentage Error"""
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Symmetric Mean Absolute Percentage Error"""
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
        mask = denominator != 0
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    
    def _calculate_direction_accuracy(self, y_true: np.ndarray, 
                                    y_pred: np.ndarray) -> float:
        """방향 예측 정확도 (시계열)"""
        if len(y_true) < 2:
            return 0.0
            
        # 차분 계산
        true_diff = np.diff(y_true)
        pred_diff = np.diff(y_pred)
        
        # 방향 일치 여부
        correct_direction = np.sign(true_diff) == np.sign(pred_diff)
        return np.mean(correct_direction) * 100
    
    def _calculate_theil_u(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Theil's U statistic"""
        numerator = np.sqrt(np.mean((y_true - y_pred) ** 2))
        denominator = np.sqrt(np.mean(y_true ** 2)) + np.sqrt(np.mean(y_pred ** 2))
        return numerator / denominator if denominator != 0 else float('inf')


class TradingMetrics:
    """트레이딩 전용 메트릭"""
    
    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, 
                             risk_free_rate: float = 0.0,
                             periods_per_year: int = 252) -> float:
        """샤프 비율 계산"""
        excess_returns = returns - risk_free_rate / periods_per_year
        if len(returns) < 2 or np.std(returns) == 0:
            return 0.0
        return np.sqrt(periods_per_year) * np.mean(excess_returns) / np.std(returns)
    
    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray,
                               risk_free_rate: float = 0.0,
                               periods_per_year: int = 252) -> float:
        """소르티노 비율 계산"""
        excess_returns = returns - risk_free_rate / periods_per_year
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) < 2:
            return 0.0
            
        downside_std = np.std(downside_returns)
        if downside_std == 0:
            return 0.0
            
        return np.sqrt(periods_per_year) * np.mean(excess_returns) / downside_std
    
    @staticmethod
    def calculate_max_drawdown(returns: np.ndarray) -> Tuple[float, int, int]:
        """최대 낙폭 계산"""
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        
        max_drawdown = np.min(drawdown)
        max_drawdown_idx = np.argmin(drawdown)
        
        # 최고점 찾기
        peak_idx = np.argmax(cumulative_returns[:max_drawdown_idx + 1])
        
        return max_drawdown, peak_idx, max_drawdown_idx
    
    @staticmethod
    def calculate_calmar_ratio(returns: np.ndarray,
                              periods_per_year: int = 252) -> float:
        """칼마 비율 계산"""
        annual_return = np.mean(returns) * periods_per_year
        max_drawdown, _, _ = TradingMetrics.calculate_max_drawdown(returns)
        
        if max_drawdown == 0:
            return 0.0
            
        return annual_return / abs(max_drawdown)
    
    @staticmethod
    def calculate_win_rate(returns: np.ndarray) -> float:
        """승률 계산"""
        if len(returns) == 0:
            return 0.0
        return np.sum(returns > 0) / len(returns) * 100
    
    @staticmethod
    def calculate_profit_factor(returns: np.ndarray) -> float:
        """이익 팩터 계산"""
        gains = returns[returns > 0]
        losses = returns[returns < 0]
        
        if len(losses) == 0:
            return float('inf') if len(gains) > 0 else 0.0
            
        total_gains = np.sum(gains)
        total_losses = abs(np.sum(losses))
        
        if total_losses == 0:
            return float('inf')
            
        return total_gains / total_losses
    
    @staticmethod
    def calculate_all_metrics(returns: np.ndarray,
                            risk_free_rate: float = 0.0,
                            periods_per_year: int = 252) -> Dict[str, float]:
        """모든 트레이딩 메트릭 계산"""
        max_dd, peak_idx, trough_idx = TradingMetrics.calculate_max_drawdown(returns)
        
        return {
            'total_return': np.prod(1 + returns) - 1,
            'annual_return': np.mean(returns) * periods_per_year,
            'annual_volatility': np.std(returns) * np.sqrt(periods_per_year),
            'sharpe_ratio': TradingMetrics.calculate_sharpe_ratio(returns, risk_free_rate, periods_per_year),
            'sortino_ratio': TradingMetrics.calculate_sortino_ratio(returns, risk_free_rate, periods_per_year),
            'max_drawdown': max_dd,
            'max_drawdown_duration': trough_idx - peak_idx,
            'calmar_ratio': TradingMetrics.calculate_calmar_ratio(returns, periods_per_year),
            'win_rate': TradingMetrics.calculate_win_rate(returns),
            'profit_factor': TradingMetrics.calculate_profit_factor(returns),
            'num_trades': len(returns),
        }


class MetricsTracker:
    """메트릭 추적 및 관리"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        self.history = []
        self.best_metrics = {}
        
    def update(self, metrics: Dict[str, float], epoch: Optional[int] = None):
        """메트릭 업데이트"""
        record = {
            'epoch': epoch if epoch is not None else len(self.history),
            'metrics': metrics.copy()
        }
        self.history.append(record)
        
        # 최고 메트릭 업데이트
        for metric_name, value in metrics.items():
            if metric_name not in self.best_metrics:
                self.best_metrics[metric_name] = {
                    'value': value,
                    'epoch': record['epoch']
                }
            else:
                # 메트릭 유형에 따라 비교 (loss는 작을수록, accuracy는 클수록 좋음)
                if 'loss' in metric_name or 'error' in metric_name:
                    if value < self.best_metrics[metric_name]['value']:
                        self.best_metrics[metric_name] = {
                            'value': value,
                            'epoch': record['epoch']
                        }
                else:
                    if value > self.best_metrics[metric_name]['value']:
                        self.best_metrics[metric_name] = {
                            'value': value,
                            'epoch': record['epoch']
                        }
    
    def get_metric_history(self, metric_name: str) -> List[float]:
        """특정 메트릭의 히스토리 반환"""
        return [record['metrics'].get(metric_name, np.nan) 
                for record in self.history]
    
    def get_dataframe(self) -> pd.DataFrame:
        """히스토리를 DataFrame으로 반환"""
        if not self.history:
            return pd.DataFrame()
            
        data = []
        for record in self.history:
            row = {'epoch': record['epoch']}
            row.update(record['metrics'])
            data.append(row)
            
        return pd.DataFrame(data)
    
    def print_summary(self):
        """메트릭 요약 출력"""
        if not self.history:
            print("No metrics recorded yet.")
            return
            
        print("\n=== Metrics Summary ===")
        print(f"Total epochs: {len(self.history)}")
        print("\nBest metrics:")
        for metric_name, info in self.best_metrics.items():
            print(f"  {metric_name}: {info['value']:.4f} (epoch {info['epoch']})")
            
        print("\nLatest metrics:")
        latest = self.history[-1]['metrics']
        for metric_name, value in latest.items():
            print(f"  {metric_name}: {value:.4f}")