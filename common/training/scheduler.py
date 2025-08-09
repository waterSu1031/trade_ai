from typing import Dict, Any, Optional, List, Union
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import numpy as np
import math
import logging


class SchedulerFactory:
    """학습률 스케줄러 생성 팩토리"""
    
    @staticmethod
    def create_scheduler(optimizer: Optimizer, config: Dict[str, Any]) -> Optional[_LRScheduler]:
        """설정에 따라 스케줄러 생성"""
        scheduler_name = config.get('scheduler', None)
        if not scheduler_name:
            return None
            
        scheduler_name = scheduler_name.lower()
        
        if scheduler_name == 'cosine':
            T_max = config.get('T_max', config.get('epochs', 100))
            eta_min = config.get('eta_min', 0)
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=T_max, eta_min=eta_min)
                
        elif scheduler_name == 'cosine_warmup':
            epochs = config.get('epochs', 100)
            warmup_epochs = config.get('warmup_epochs', 5)
            return CosineAnnealingWarmRestarts(
                optimizer, T_0=warmup_epochs, T_mult=1, 
                eta_min=config.get('eta_min', 0))
                
        elif scheduler_name == 'step':
            step_size = config.get('step_size', 30)
            gamma = config.get('gamma', 0.1)
            return torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=gamma)
                
        elif scheduler_name == 'multistep':
            milestones = config.get('milestones', [30, 60, 90])
            gamma = config.get('gamma', 0.1)
            return torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=milestones, gamma=gamma)
                
        elif scheduler_name == 'exponential':
            gamma = config.get('gamma', 0.95)
            return torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=gamma)
                
        elif scheduler_name == 'reduce_on_plateau':
            mode = config.get('mode', 'min')
            factor = config.get('factor', 0.5)
            patience = config.get('scheduler_patience', 10)
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode=mode, factor=factor, patience=patience,
                min_lr=config.get('min_lr', 1e-6))
                
        elif scheduler_name == 'cyclic':
            base_lr = config.get('base_lr', 1e-4)
            max_lr = config.get('max_lr', 1e-2)
            step_size_up = config.get('step_size_up', 2000)
            return torch.optim.lr_scheduler.CyclicLR(
                optimizer, base_lr=base_lr, max_lr=max_lr,
                step_size_up=step_size_up)
                
        elif scheduler_name == 'one_cycle':
            max_lr = config.get('max_lr', config.get('learning_rate', 1e-3))
            epochs = config.get('epochs', 100)
            steps_per_epoch = config.get('steps_per_epoch', 100)
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=max_lr, total_steps=epochs * steps_per_epoch)
                
        elif scheduler_name == 'polynomial':
            total_iters = config.get('total_iters', 1000)
            power = config.get('power', 1.0)
            return PolynomialLR(optimizer, total_iters=total_iters, power=power)
            
        elif scheduler_name == 'warmup_linear':
            warmup_steps = config.get('warmup_steps', 1000)
            total_steps = config.get('total_steps', 10000)
            return WarmupLinearSchedule(
                optimizer, warmup_steps=warmup_steps, t_total=total_steps)
                
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")


class CosineAnnealingWarmRestarts(_LRScheduler):
    """코사인 어닐링 with Warm Restart"""
    
    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0, last_epoch=-1):
        """내부 헬퍼 메서드"""
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.T_cur = 0
        super(CosineAnnealingWarmRestarts, self).__init__(optimizer, last_epoch)
        
    def get_lr(self):
        """값을 가져와 반환"""
        return [self.eta_min + (base_lr - self.eta_min) * 
                (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
                for base_lr in self.base_lrs]
                
    def step(self, epoch=None):
        """step 함수"""
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.T_cur = self.T_cur - self.T_i
                self.T_i = self.T_i * self.T_mult
        else:
            if epoch < 0:
                raise ValueError("epoch must be non-negative")
            if epoch >= self.T_0:
                if self.T_mult == 1:
                    self.T_cur = epoch % self.T_0
                else:
                    n = int(math.log((epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
                    self.T_cur = epoch - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
                    self.T_i = self.T_0 * self.T_mult ** (n)
            else:
                self.T_i = self.T_0
                self.T_cur = epoch
                
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


class PolynomialLR(_LRScheduler):
    """다항식 학습률 감소"""
    
    def __init__(self, optimizer, total_iters, power=1.0, last_epoch=-1):
        """내부 헬퍼 메서드"""
        self.total_iters = total_iters
        self.power = power
        super(PolynomialLR, self).__init__(optimizer, last_epoch)
        
    def get_lr(self):
        """값을 가져와 반환"""
        if self.last_epoch == 0 or self.last_epoch > self.total_iters:
            return [group['lr'] for group in self.optimizer.param_groups]
            
        decay_factor = ((1.0 - self.last_epoch / self.total_iters) / 
                       (1.0 - (self.last_epoch - 1) / self.total_iters)) ** self.power
        return [group['lr'] * decay_factor for group in self.optimizer.param_groups]


class WarmupLinearSchedule(_LRScheduler):
    """Linear warmup and linear decay"""
    
    def __init__(self, optimizer, warmup_steps, t_total, last_epoch=-1):
        """내부 헬퍼 메서드"""
        self.warmup_steps = warmup_steps
        self.t_total = t_total
        super(WarmupLinearSchedule, self).__init__(optimizer, last_epoch)
        
    def get_lr(self):
        """값을 가져와 반환"""
        if self.last_epoch < self.warmup_steps:
            return [base_lr * self.last_epoch / self.warmup_steps 
                   for base_lr in self.base_lrs]
        return [base_lr * (self.t_total - self.last_epoch) / 
               (self.t_total - self.warmup_steps) for base_lr in self.base_lrs]


class WarmupCosineSchedule(_LRScheduler):
    """Cosine 스케줄링 with Linear warmup"""
    
    def __init__(self, optimizer, warmup_steps, t_total, cycles=0.5, last_epoch=-1):
        """내부 헬퍼 메서드"""
        self.warmup_steps = warmup_steps
        self.t_total = t_total
        self.cycles = cycles
        super(WarmupCosineSchedule, self).__init__(optimizer, last_epoch)
        
    def get_lr(self):
        """값을 가져와 반환"""
        if self.last_epoch < self.warmup_steps:
            return [base_lr * self.last_epoch / self.warmup_steps 
                   for base_lr in self.base_lrs]
        progress = (self.last_epoch - self.warmup_steps) / (self.t_total - self.warmup_steps)
        return [base_lr * (0.5 * (1.0 + math.cos(math.pi * self.cycles * 2.0 * progress)))
               for base_lr in self.base_lrs]


class NoamScheduler(_LRScheduler):
    """Noam 스케줄러 (Transformer 논문)"""
    
    def __init__(self, optimizer, d_model, warmup_steps=4000, last_epoch=-1):
        """내부 헬퍼 메서드"""
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super(NoamScheduler, self).__init__(optimizer, last_epoch)
        
    def get_lr(self):
        """값을 가져와 반환"""
        step = max(1, self.last_epoch)
        scale = self.d_model ** (-0.5) * min(step ** (-0.5), 
                                             step * self.warmup_steps ** (-1.5))
        return [base_lr * scale for base_lr in self.base_lrs]


class AdaptiveScheduler:
    """적응적 학습률 스케줄러"""
    
    def __init__(self, optimizer: Optimizer, 
        """내부 헬퍼 메서드"""
                 initial_lr: float,
                 patience: int = 10,
                 factor: float = 0.5,
                 threshold: float = 1e-4):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.patience = patience
        self.factor = factor
        self.threshold = threshold
        
        self.best_loss = float('inf')
        self.wait = 0
        self.lr_history = [initial_lr]
        
    def step(self, current_loss: float):
        """손실 기반 학습률 조정"""
        if current_loss < self.best_loss - self.threshold:
            self.best_loss = current_loss
            self.wait = 0
        else:
            self.wait += 1
            
        if self.wait >= self.patience:
            # 학습률 감소
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.factor
                self.lr_history.append(param_group['lr'])
                logging.info(f"Reducing learning rate to {param_group['lr']}")
            self.wait = 0
            
    def get_last_lr(self) -> List[float]:
        """현재 학습률 반환"""
        return [group['lr'] for group in self.optimizer.param_groups]


class SchedulerManager:
    """여러 스케줄러를 관리하는 클래스"""
    
    def __init__(self, schedulers: List[_LRScheduler]):
        """내부 헬퍼 메서드"""
        self.schedulers = schedulers
        
    def step(self, metrics: Optional[float] = None, epoch: Optional[int] = None):
        """모든 스케줄러 업데이트"""
        for scheduler in self.schedulers:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if metrics is not None:
                    scheduler.step(metrics)
            else:
                scheduler.step(epoch)
                
    def get_last_lr(self) -> List[float]:
        """모든 스케줄러의 현재 학습률"""
        all_lrs = []
        for scheduler in self.schedulers:
            all_lrs.extend(scheduler.get_last_lr())
        return all_lrs
        
    def state_dict(self) -> List[Dict[str, Any]]:
        """모든 스케줄러의 상태"""
        return [scheduler.state_dict() for scheduler in self.schedulers]
        
    def load_state_dict(self, state_dicts: List[Dict[str, Any]]):
        """모든 스케줄러의 상태 로드"""
        for scheduler, state_dict in zip(self.schedulers, state_dicts):
            scheduler.load_state_dict(state_dict)