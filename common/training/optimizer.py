from typing import Dict, Any, Optional, List, Tuple, Union
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import numpy as np
import logging


class OptimizerFactory:
    """옵티마이저 생성 팩토리"""
    
    @staticmethod
    def create_optimizer(model: nn.Module, config: Dict[str, Any]) -> Optimizer:
        """설정에 따라 옵티마이저 생성"""
        optimizer_name = config.get('optimizer', 'adam').lower()
        lr = config.get('learning_rate', 1e-3)
        weight_decay = config.get('weight_decay', 0)
        
        # 파라미터 그룹 설정 (다른 학습률 적용 가능)
        param_groups = OptimizerFactory._get_parameter_groups(model, config)
        
        if optimizer_name == 'adam':
            betas = config.get('betas', (0.9, 0.999))
            eps = config.get('eps', 1e-8)
            return torch.optim.Adam(param_groups, lr=lr, betas=betas, 
                                  eps=eps, weight_decay=weight_decay)
                                  
        elif optimizer_name == 'adamw':
            betas = config.get('betas', (0.9, 0.999))
            eps = config.get('eps', 1e-8)
            return torch.optim.AdamW(param_groups, lr=lr, betas=betas,
                                   eps=eps, weight_decay=weight_decay)
                                   
        elif optimizer_name == 'sgd':
            momentum = config.get('momentum', 0.9)
            nesterov = config.get('nesterov', True)
            return torch.optim.SGD(param_groups, lr=lr, momentum=momentum,
                                 weight_decay=weight_decay, nesterov=nesterov)
                                 
        elif optimizer_name == 'rmsprop':
            alpha = config.get('alpha', 0.99)
            eps = config.get('eps', 1e-8)
            momentum = config.get('momentum', 0)
            return torch.optim.RMSprop(param_groups, lr=lr, alpha=alpha,
                                     eps=eps, momentum=momentum,
                                     weight_decay=weight_decay)
                                     
        elif optimizer_name == 'lamb':
            # LAMB optimizer (Large Batch Optimization)
            return LAMB(param_groups, lr=lr, weight_decay=weight_decay)
            
        elif optimizer_name == 'radam':
            # Rectified Adam
            return RAdam(param_groups, lr=lr, weight_decay=weight_decay)
            
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
            
    @staticmethod
    def _get_parameter_groups(model: nn.Module, config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """파라미터 그룹 설정"""
        # 기본: 모든 파라미터를 하나의 그룹으로
        if not config.get('use_parameter_groups', False):
            return model.parameters()
            
        # 레이어별 다른 학습률 적용
        no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
        
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': config.get('weight_decay', 0.01),
            },
            {
                'params': [p for n, p in model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
            }
        ]
        
        return optimizer_grouped_parameters


class LAMB(Optimizer):
    """Layer-wise Adaptive Moments optimizer for Batch training (LAMB)"""
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
        """내부 헬퍼 메서드"""
                 weight_decay=0, adam=False):
        defaults = dict(lr=lr, betas=betas, eps=eps,
                       weight_decay=weight_decay, adam=adam)
        super(LAMB, self).__init__(params, defaults)
        
    def step(self, closure=None):
        """단일 최적화 스텝 수행"""
        loss = None
        if closure is not None:
            loss = closure()
            
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('LAMB does not support sparse gradients')
                    
                state = self.state[p]
                
                # State 초기화
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                    
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                
                state['step'] += 1
                
                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                # Apply bias correction
                exp_avg_bias_corrected = exp_avg / bias_correction1
                exp_avg_sq_bias_corrected = exp_avg_sq / bias_correction2
                
                # Adam update
                update = exp_avg_bias_corrected / (exp_avg_sq_bias_corrected.sqrt() + group['eps'])
                
                # Weight decay
                if group['weight_decay'] != 0:
                    update.add_(p.data, alpha=group['weight_decay'])
                    
                # Layer adaptation
                if not group['adam']:
                    trust_ratio = 1
                    
                    w_norm = p.data.pow(2).sum().sqrt()
                    g_norm = update.pow(2).sum().sqrt()
                    
                    if w_norm > 0 and g_norm > 0:
                        trust_ratio = w_norm / g_norm
                        
                    state['trust_ratio'] = trust_ratio
                    update.mul_(trust_ratio)
                    
                p.data.add_(update, alpha=-group['lr'])
                
        return loss


class RAdam(Optimizer):
    """Rectified Adam optimizer"""
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
        """내부 헬퍼 메서드"""
                 weight_decay=0, degenerated_to_sgd=True):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                       degenerated_to_sgd=degenerated_to_sgd)
        super(RAdam, self).__init__(params, defaults)
        
    def step(self, closure=None):
        """단일 최적화 스텝 수행"""
        loss = None
        if closure is not None:
            loss = closure()
            
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('RAdam does not support sparse gradients')
                    
                state = self.state[p]
                
                # State 초기화
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                    
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                state['step'] += 1
                beta2_t = beta2 ** state['step']
                N_sma_max = 2 / (1 - beta2) - 1
                N_sma = N_sma_max - 2 * state['step'] * beta2_t / (1 - beta2_t)
                
                # Weight decay
                if group['weight_decay'] != 0:
                    p.data.add_(p.data, alpha=-group['weight_decay'] * group['lr'])
                    
                # 적응적 모멘텀
                if N_sma >= 5:
                    step_size = group['lr'] * np.sqrt(
                        (1 - beta2_t) * (N_sma - 4) / (N_sma_max - 4) * 
                        (N_sma - 2) / N_sma * N_sma_max / (N_sma_max - 2)
                    ) / (1 - beta1 ** state['step'])
                    denom = exp_avg_sq.sqrt().add_(group['eps'])
                    p.data.addcdiv_(exp_avg, denom, value=-step_size)
                elif group['degenerated_to_sgd']:
                    step_size = group['lr'] / (1 - beta1 ** state['step'])
                    p.data.add_(exp_avg, alpha=-step_size)
                    
        return loss


class GradientClipping:
    """그래디언트 클리핑 유틸리티"""
    
    @staticmethod
    def clip_grad_norm(model: nn.Module, max_norm: float) -> float:
        """그래디언트 norm 클리핑"""
        return nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        
    @staticmethod
    def clip_grad_value(model: nn.Module, clip_value: float):
        """그래디언트 값 클리핑"""
        nn.utils.clip_grad_value_(model.parameters(), clip_value)
        
    @staticmethod
    def adaptive_clip_grad(model: nn.Module, clip_factor: float = 0.01,
                          eps: float = 1e-3) -> float:
        """적응적 그래디언트 클리핑"""
        parameters = [p for p in model.parameters() if p.grad is not None]
        if len(parameters) == 0:
            return 0.0
            
        # 파라미터와 그래디언트의 norm 계산
        param_norm = torch.sqrt(sum(p.data.norm(2) ** 2 for p in parameters))
        grad_norm = torch.sqrt(sum(p.grad.data.norm(2) ** 2 for p in parameters))
        
        # 클리핑 임계값 계산
        max_norm = clip_factor * param_norm / (grad_norm + eps)
        
        # 클리핑 적용
        return nn.utils.clip_grad_norm_(parameters, max_norm)


class DifferentialLearningRate:
    """레이어별 차등 학습률 적용"""
    
    @staticmethod
    def get_parameter_groups(model: nn.Module, base_lr: float,
                           layer_decay: float = 0.95) -> List[Dict[str, Any]]:
        """레이어 깊이에 따라 학습률 감소"""
        parameter_groups = []
        
        # 레이어 이름으로 정렬
        named_params = list(model.named_parameters())
        
        # 레이어 깊이 계산
        depths = {}
        for name, param in named_params:
            depth = name.count('.')
            if depth not in depths:
                depths[depth] = []
            depths[depth].append((name, param))
            
        # 깊이별로 파라미터 그룹 생성
        max_depth = max(depths.keys())
        for depth in sorted(depths.keys()):
            lr = base_lr * (layer_decay ** (max_depth - depth))
            params = [param for _, param in depths[depth]]
            parameter_groups.append({'params': params, 'lr': lr})
            
        return parameter_groups