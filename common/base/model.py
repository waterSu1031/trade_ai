from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from pathlib import Path


class BaseModel(ABC, nn.Module):
    """모든 AI 모델의 기본 추상 클래스"""
    
    def __init__(self, config: Dict[str, Any]):
        """설정을 받아 모델을 초기화하고 디바이스를 설정"""
        super().__init__()
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self._build_model()
        
    @abstractmethod
    def _build_model(self):
        """모델 아키텍처를 정의하는 추상 메서드"""
        pass
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """순전파를 수행하는 추상 메서드"""
        pass
    
    @abstractmethod
    def loss(self, pred: torch.Tensor, target: torch.Tensor, **kwargs) -> torch.Tensor:
        """손실을 계산하는 추상 메서드"""
        pass
    
    def predict(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """평가 모드에서 예측 수행"""
        self.eval()
        with torch.no_grad():
            return self.forward(x, **kwargs)
    
    def save(self, path: Path, optimizer: Optional[torch.optim.Optimizer] = None, 
             epoch: Optional[int] = None, **kwargs):
        """모델과 옵티마이저 상태를 파일로 저장"""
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
        """저장된 모델과 옵티마이저 상태를 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        return checkpoint
    
    def count_parameters(self) -> int:
        """학습 가능한 파라미터의 총 개수를 반환"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size(self) -> float:
        """모델의 메모리 크기를 MB 단위로 반환"""
        param_size = 0
        buffer_size = 0
        
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
            
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb