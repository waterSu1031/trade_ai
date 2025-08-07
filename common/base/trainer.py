from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple, Callable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import time
from tqdm import tqdm
import numpy as np


class BaseTrainer(ABC):
    """
    모든 학습 로직의 기본 추상 클래스
    """
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        Args:
            model: 학습할 모델
            train_loader: 학습 데이터 로더
            val_loader: 검증 데이터 로더
            config: 학습 설정
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or {}
        
        # 기본 설정
        self.device = torch.device(self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.epochs = self.config.get('epochs', 100)
        self.learning_rate = self.config.get('learning_rate', 1e-3)
        self.checkpoint_dir = Path(self.config.get('checkpoint_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 옵티마이저 및 스케줄러 설정
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # 학습 기록
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': {},
            'val_metrics': {}
        }
        
        # 조기 종료 설정
        self.early_stopping_patience = self.config.get('early_stopping_patience', 10)
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # 모델을 디바이스로 이동
        self.model.to(self.device)
        
    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """한 에폭 학습"""
        pass
    
    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """검증 수행"""
        pass
    
    def train(self, callbacks: Optional[List[Callable]] = None) -> Dict[str, Any]:
        """전체 학습 루프"""
        callbacks = callbacks or []
        
        for epoch in range(self.epochs):
            # 학습
            train_metrics = self.train_epoch()
            self.history['train_loss'].append(train_metrics['loss'])
            
            # 검증
            if self.val_loader:
                val_metrics = self.validate()
                self.history['val_loss'].append(val_metrics['loss'])
                
                # 조기 종료 체크
                if self._check_early_stopping(val_metrics['loss']):
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    break
                    
                # 최고 모델 저장
                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint(epoch, is_best=True)
            
            # 스케줄러 업데이트
            if self.scheduler:
                self.scheduler.step()
            
            # 콜백 실행
            for callback in callbacks:
                callback(self, epoch, train_metrics, val_metrics if self.val_loader else None)
            
            # 주기적 체크포인트
            if (epoch + 1) % self.config.get('checkpoint_interval', 10) == 0:
                self.save_checkpoint(epoch)
                
        return self.history
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """옵티마이저 생성"""
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        
        if optimizer_name == 'adam':
            return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        elif optimizer_name == 'sgd':
            return torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, 
                                   momentum=self.config.get('momentum', 0.9))
        elif optimizer_name == 'adamw':
            return torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                     weight_decay=self.config.get('weight_decay', 1e-4))
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """학습률 스케줄러 생성"""
        scheduler_name = self.config.get('scheduler', None)
        if not scheduler_name:
            return None
            
        if scheduler_name == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs)
        elif scheduler_name == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, 
                step_size=self.config.get('step_size', 30),
                gamma=self.config.get('gamma', 0.1))
        elif scheduler_name == 'reduce_on_plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.config.get('factor', 0.5),
                patience=self.config.get('scheduler_patience', 5))
        else:
            return None
    
    def _check_early_stopping(self, val_loss: float) -> bool:
        """조기 종료 체크"""
        if val_loss < self.best_val_loss:
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            return self.patience_counter >= self.early_stopping_patience
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """체크포인트 저장"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'history': self.history,
            'config': self.config
        }
        
        if is_best:
            path = self.checkpoint_dir / 'best_model.pth'
        else:
            path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
            
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: Path):
        """체크포인트 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        self.history = checkpoint.get('history', self.history)
        
        return checkpoint['epoch']