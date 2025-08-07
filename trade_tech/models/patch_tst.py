import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple
import math

from ...common.base.model import BaseModel
from ...common.utils.registry import register_model


class PositionalEncoding(nn.Module):
    """위치 인코딩"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0).transpose(0, 1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [seq_len, batch_size, d_model]
        """
        return x + self.pe[:x.size(0), :]


class PatchEmbedding(nn.Module):
    """시계열을 패치로 나누고 임베딩"""
    
    def __init__(self, 
                 patch_len: int,
                 stride: int,
                 in_channels: int,
                 embed_dim: int,
                 norm_layer: Optional[nn.Module] = None):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.in_channels = in_channels
        
        # 패치를 임베딩으로 변환
        self.projection = nn.Linear(patch_len * in_channels, embed_dim)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, in_channels]
        Returns:
            [batch_size, num_patches, embed_dim]
        """
        B, L, C = x.shape
        
        # 패치로 나누기
        num_patches = (L - self.patch_len) // self.stride + 1
        patches = torch.zeros(B, num_patches, self.patch_len * C).to(x.device)
        
        for i in range(num_patches):
            start = i * self.stride
            end = start + self.patch_len
            patch = x[:, start:end, :].reshape(B, -1)
            patches[:, i, :] = patch
            
        # 임베딩
        embeddings = self.projection(patches)
        embeddings = self.norm(embeddings)
        
        return embeddings


@register_model('patch_tst', 
               default_config={
                   'seq_len': 336,
                   'pred_len': 96,
                   'patch_len': 16,
                   'stride': 8,
                   'n_features': 7,
                   'd_model': 128,
                   'n_heads': 8,
                   'n_layers': 3,
                   'd_ff': 256,
                   'dropout': 0.2,
                   'activation': 'gelu',
                   'norm_eps': 1e-5
               },
               description='PatchTST: Patch-based Time Series Transformer')
class PatchTST(BaseModel):
    """
    PatchTST: 시계열을 패치로 나누어 처리하는 Transformer 모델
    
    Reference: 
    A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
    def _build_model(self):
        """모델 아키텍처 구성"""
        # 설정 추출
        self.seq_len = self.config['seq_len']
        self.pred_len = self.config['pred_len']
        self.patch_len = self.config.get('patch_len', 16)
        self.stride = self.config.get('stride', 8)
        self.n_features = self.config['n_features']
        
        d_model = self.config.get('d_model', 128)
        n_heads = self.config.get('n_heads', 8)
        n_layers = self.config.get('n_layers', 3)
        d_ff = self.config.get('d_ff', 256)
        dropout = self.config.get('dropout', 0.2)
        activation = self.config.get('activation', 'gelu')
        norm_eps = self.config.get('norm_eps', 1e-5)
        
        # 패치 개수 계산
        self.num_patches = (self.seq_len - self.patch_len) // self.stride + 1
        
        # 레이어 구성
        # 1. 패치 임베딩
        self.patch_embedding = PatchEmbedding(
            patch_len=self.patch_len,
            stride=self.stride,
            in_channels=self.n_features,
            embed_dim=d_model,
            norm_layer=nn.LayerNorm
        )
        
        # 2. 위치 인코딩
        self.positional_encoding = PositionalEncoding(d_model)
        
        # 3. Transformer 인코더
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation=activation,
            layer_norm_eps=norm_eps,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )
        
        # 4. 예측 헤드
        self.flatten = nn.Flatten(start_dim=1)
        self.prediction_head = nn.Sequential(
            nn.Linear(self.num_patches * d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, self.pred_len * self.n_features)
        )
        
        # 5. RevIN (Reversible Instance Normalization)
        self.revin = RevIN(self.n_features, eps=norm_eps)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, n_features]
            mask: Optional mask for transformer
        Returns:
            [batch_size, pred_len, n_features]
        """
        # RevIN 정규화
        x = self.revin(x, mode='norm')
        
        # 패치 임베딩
        patches = self.patch_embedding(x)  # [B, num_patches, d_model]
        
        # 위치 인코딩 (batch_first=False로 변환)
        patches = patches.transpose(0, 1)  # [num_patches, B, d_model]
        patches = self.positional_encoding(patches)
        patches = patches.transpose(0, 1)  # [B, num_patches, d_model]
        
        # Transformer 인코더
        encoded = self.transformer_encoder(patches, mask=mask)
        
        # 예측
        flattened = self.flatten(encoded)  # [B, num_patches * d_model]
        predictions = self.prediction_head(flattened)  # [B, pred_len * n_features]
        predictions = predictions.reshape(-1, self.pred_len, self.n_features)
        
        # RevIN 역정규화
        predictions = self.revin(predictions, mode='denorm')
        
        return predictions
    
    def loss(self, pred: torch.Tensor, target: torch.Tensor, 
             mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """손실 함수 계산"""
        if mask is not None:
            # 마스크가 있는 경우 해당 위치만 손실 계산
            masked_pred = pred[mask]
            masked_target = target[mask]
            return F.mse_loss(masked_pred, masked_target)
        else:
            return F.mse_loss(pred, target)
    
    def predict(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """예측 모드"""
        self.eval()
        with torch.no_grad():
            return self.forward(x, **kwargs)


class RevIN(nn.Module):
    """
    Reversible Instance Normalization
    시계열의 분포 변화를 처리하기 위한 정규화 기법
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
            
    def forward(self, x: torch.Tensor, mode: str = 'norm') -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, num_features]
            mode: 'norm' or 'denorm'
        """
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}")
            
        return x
    
    def _get_statistics(self, x: torch.Tensor):
        """평균과 표준편차 계산 및 저장"""
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """정규화"""
        x = (x - self.mean) / self.std
        
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
            
        return x
    
    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """역정규화"""
        if self.affine:
            x = (x - self.affine_bias) / self.affine_weight
            
        x = x * self.std + self.mean
        return x


class PatchTSTForecaster:
    """PatchTST를 사용한 시계열 예측기"""
    
    def __init__(self, model: PatchTST, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.seq_len = config['seq_len']
        self.pred_len = config['pred_len']
        
    def multi_step_forecast(self, 
                          initial_sequence: torch.Tensor,
                          n_steps: int) -> torch.Tensor:
        """다단계 예측"""
        device = initial_sequence.device
        predictions = []
        
        # 현재 시퀀스
        current_seq = initial_sequence.clone()
        
        # 필요한 예측 횟수 계산
        n_predictions = (n_steps + self.pred_len - 1) // self.pred_len
        
        for _ in range(n_predictions):
            # 예측
            pred = self.model.predict(current_seq)
            predictions.append(pred)
            
            # 시퀀스 업데이트 (슬라이딩 윈도우)
            current_seq = torch.cat([
                current_seq[:, self.pred_len:, :],
                pred
            ], dim=1)
            
        # 결과 결합
        all_predictions = torch.cat(predictions, dim=1)
        
        # 필요한 길이만큼 자르기
        return all_predictions[:, :n_steps, :]
    
    def forecast_with_uncertainty(self,
                                sequence: torch.Tensor,
                                n_samples: int = 100,
                                dropout_rate: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """불확실성을 포함한 예측 (MC Dropout)"""
        # 드롭아웃 활성화
        self.model.train()
        
        # 임시로 드롭아웃 비율 설정
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout_rate
                
        predictions = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.model(sequence)
                predictions.append(pred)
                
        predictions = torch.stack(predictions)
        
        # 평균과 표준편차
        mean_pred = predictions.mean(dim=0)
        std_pred = predictions.std(dim=0)
        
        # 모델을 다시 평가 모드로
        self.model.eval()
        
        return mean_pred, std_pred