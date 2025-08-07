from typing import Optional, Callable, Dict, Any
import numpy as np
import logging
from pathlib import Path
import torch
import torch.nn as nn


class EarlyStopping:
    """조기 종료 구현"""
    
    def __init__(self, 
                 patience: int = 10,
                 min_delta: float = 0,
                 mode: str = 'min',
                 verbose: bool = True,
                 save_best_weights: bool = True,
                 restore_best_weights: bool = True):
        """
        Args:
            patience: 개선이 없을 때 기다릴 에폭 수
            min_delta: 개선으로 간주할 최소 변화량
            mode: 'min' 또는 'max' (메트릭이 작을수록/클수록 좋은지)
            verbose: 로깅 여부
            save_best_weights: 최고 가중치 저장 여부
            restore_best_weights: 종료 시 최고 가중치 복원 여부
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.save_best_weights = save_best_weights
        self.restore_best_weights = restore_best_weights
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_weights = None
        
        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        elif mode == 'max':
            self.monitor_op = np.greater
            self.min_delta *= 1
        else:
            raise ValueError(f"Mode must be 'min' or 'max', got {mode}")
            
    def __call__(self, score: float, model: Optional[nn.Module] = None) -> bool:
        """
        조기 종료 체크
        
        Args:
            score: 현재 메트릭 값
            model: 모델 (가중치 저장용)
            
        Returns:
            조기 종료 여부
        """
        if self.best_score is None:
            self.best_score = score
            if self.save_best_weights and model is not None:
                self._save_checkpoint(model)
        elif self.monitor_op(score - self.min_delta, self.best_score):
            # 개선됨
            self.best_score = score
            self.counter = 0
            if self.save_best_weights and model is not None:
                self._save_checkpoint(model)
            if self.verbose:
                logging.info(f'EarlyStopping: Validation score improved to {score:.4f}')
        else:
            # 개선 안됨
            self.counter += 1
            if self.verbose:
                logging.info(f'EarlyStopping: No improvement for {self.counter} epochs')
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logging.info('EarlyStopping: Stopping training')
                if self.restore_best_weights and model is not None and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                    if self.verbose:
                        logging.info('EarlyStopping: Restored best weights')
                        
        return self.early_stop
        
    def _save_checkpoint(self, model: nn.Module):
        """최고 모델 가중치 저장"""
        self.best_weights = model.state_dict().copy()
        
    def reset(self):
        """상태 초기화"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_weights = None


class AdaptiveEarlyStopping(EarlyStopping):
    """적응적 조기 종료"""
    
    def __init__(self, 
                 initial_patience: int = 10,
                 patience_increase_factor: float = 1.5,
                 patience_increase_threshold: float = 0.01,
                 max_patience: int = 50,
                 **kwargs):
        """
        Args:
            initial_patience: 초기 patience
            patience_increase_factor: patience 증가 비율
            patience_increase_threshold: patience 증가를 위한 개선 임계값
            max_patience: 최대 patience
        """
        super().__init__(patience=initial_patience, **kwargs)
        self.initial_patience = initial_patience
        self.patience_increase_factor = patience_increase_factor
        self.patience_increase_threshold = patience_increase_threshold
        self.max_patience = max_patience
        
    def __call__(self, score: float, model: Optional[nn.Module] = None) -> bool:
        """적응적 조기 종료 체크"""
        if self.best_score is not None:
            # 큰 개선이 있으면 patience 증가
            relative_improvement = abs((score - self.best_score) / self.best_score)
            if (self.monitor_op(score, self.best_score) and 
                relative_improvement > self.patience_increase_threshold):
                new_patience = int(self.patience * self.patience_increase_factor)
                self.patience = min(new_patience, self.max_patience)
                if self.verbose:
                    logging.info(f'AdaptiveEarlyStopping: Increased patience to {self.patience}')
                    
        return super().__call__(score, model)


class MultiMetricEarlyStopping:
    """여러 메트릭을 고려한 조기 종료"""
    
    def __init__(self, 
                 metrics_config: Dict[str, Dict[str, Any]],
                 aggregation: str = 'all',
                 verbose: bool = True):
        """
        Args:
            metrics_config: 메트릭별 설정
                예: {'val_loss': {'mode': 'min', 'patience': 10, 'weight': 0.7},
                     'val_acc': {'mode': 'max', 'patience': 15, 'weight': 0.3}}
            aggregation: 'all' (모든 메트릭), 'any' (하나라도), 'weighted' (가중 평균)
            verbose: 로깅 여부
        """
        self.early_stoppers = {}
        self.weights = {}
        
        for metric_name, config in metrics_config.items():
            self.early_stoppers[metric_name] = EarlyStopping(
                patience=config.get('patience', 10),
                min_delta=config.get('min_delta', 0),
                mode=config.get('mode', 'min'),
                verbose=False
            )
            self.weights[metric_name] = config.get('weight', 1.0)
            
        self.aggregation = aggregation
        self.verbose = verbose
        
    def __call__(self, metrics: Dict[str, float], model: Optional[nn.Module] = None) -> bool:
        """다중 메트릭 조기 종료 체크"""
        stops = {}
        
        for metric_name, value in metrics.items():
            if metric_name in self.early_stoppers:
                stops[metric_name] = self.early_stoppers[metric_name](value, model)
                
        if self.aggregation == 'all':
            # 모든 메트릭이 조기 종료 조건 만족
            early_stop = all(stops.values()) if stops else False
        elif self.aggregation == 'any':
            # 하나라도 조기 종료 조건 만족
            early_stop = any(stops.values()) if stops else False
        elif self.aggregation == 'weighted':
            # 가중 평균으로 결정
            if not stops:
                early_stop = False
            else:
                weighted_sum = sum(
                    self.weights[name] * (1 if stop else 0) 
                    for name, stop in stops.items()
                )
                total_weight = sum(self.weights[name] for name in stops.keys())
                early_stop = (weighted_sum / total_weight) > 0.5
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")
            
        if self.verbose and early_stop:
            logging.info(f'MultiMetricEarlyStopping: Stopping with metrics {metrics}')
            
        return early_stop
        
    def reset(self):
        """모든 조기 종료 객체 초기화"""
        for early_stopper in self.early_stoppers.values():
            early_stopper.reset()


class PatienceScheduler:
    """학습 진행에 따라 patience를 조정하는 스케줄러"""
    
    def __init__(self, 
                 early_stopping: EarlyStopping,
                 schedule: Dict[int, int]):
        """
        Args:
            early_stopping: 조기 종료 객체
            schedule: 에폭별 patience 설정
                예: {0: 5, 50: 10, 100: 20}
        """
        self.early_stopping = early_stopping
        self.schedule = dict(sorted(schedule.items()))
        
    def update(self, epoch: int):
        """현재 에폭에 맞게 patience 업데이트"""
        for schedule_epoch, patience in reversed(self.schedule.items()):
            if epoch >= schedule_epoch:
                self.early_stopping.patience = patience
                break


class ValidationPlateauHandler:
    """검증 정체 구간 처리"""
    
    def __init__(self, 
                 patience: int = 5,
                 cooldown: int = 3,
                 factor: float = 0.5,
                 min_lr: float = 1e-6):
        """
        Args:
            patience: 정체 판단 에폭 수
            cooldown: 조치 후 대기 에폭 수
            factor: 학습률 감소 비율
            min_lr: 최소 학습률
        """
        self.patience = patience
        self.cooldown = cooldown
        self.factor = factor
        self.min_lr = min_lr
        
        self.wait = 0
        self.cooldown_counter = 0
        self.best = None
        
    def __call__(self, metric: float, optimizer: torch.optim.Optimizer) -> bool:
        """정체 구간 체크 및 처리"""
        if self.best is None:
            self.best = metric
            
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return False
            
        if metric < self.best:
            self.best = metric
            self.wait = 0
        else:
            self.wait += 1
            
        if self.wait >= self.patience:
            # 학습률 감소
            for param_group in optimizer.param_groups:
                old_lr = param_group['lr']
                new_lr = max(old_lr * self.factor, self.min_lr)
                param_group['lr'] = new_lr
                logging.info(f'Reduced learning rate from {old_lr} to {new_lr}')
                
            self.wait = 0
            self.cooldown_counter = self.cooldown
            return True
            
        return False