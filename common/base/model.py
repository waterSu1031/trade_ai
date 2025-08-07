from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from pathlib import Path


class BaseModel(ABC, nn.Module):
    """
    모든 AI 모델의 기본 추상 클래스
    Tech, Port, Fund 모듈의 모든 모델은 이 클래스를 상속받아야 함
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self._build_model()
        
    @abstractmethod
    def _build_model(self):
        """모델 아키텍처를 정의하는 메서드"""
        pass
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """순전파 메서드"""
        pass
    
    @abstractmethod
    def loss(self, pred: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
        """손실 함수 계산"""
        pass
    
    def predict(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """예측 모드에서 실행 (기본: forward와 동일)"""
        self.eval()
        with torch.no_grad():
            return self.forward(x, **kwargs)
    
    def save(self, path: Path, optimizer: Optional[torch.optim.Optimizer] = None, 
             epoch: Optional[int] = None, **kwargs):
        """모델 저장"""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'epoch': epoch
        }
        if optimizer:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        checkpoint.update(kwargs)
        
        torch.save(checkpoint, path)
    
    def load(self, path: Path, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        return checkpoint
    
    def count_parameters(self) -> int:
        """학습 가능한 파라미터 수 계산"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size(self) -> float:
        """모델 크기 (MB) 반환"""
        param_size = 0
        buffer_size = 0
        
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
            
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb