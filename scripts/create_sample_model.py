#!/usr/bin/env python3
"""
PatchTST 샘플 모델 생성 및 MLflow 등록
실제 운영 환경에서 사용할 수 있는 더미 모델을 생성합니다.
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import json
import pickle
import warnings

# 프로젝트 루트 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings("ignore")

class SimplePatchTST(nn.Module):
    """간단한 PatchTST 구현체 (데모용)"""
    
    def __init__(self, 
                 seq_len=256,
                 pred_len=96, 
                 patch_len=16,
                 n_features=7,
                 d_model=128,
                 n_heads=8,
                 n_layers=3,
                 dropout=0.1):
        """패치 기반 시계열 모델을 초기화"""
        super(SimplePatchTST, self).__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len  
        self.patch_len = patch_len
        self.n_features = n_features
        self.d_model = d_model
        
        # Patching parameters - 입력 시퀀스 길이 조정
        self.input_len = seq_len - pred_len  # 실제 입력 길이
        self.n_patches = self.input_len // patch_len
        
        # Linear projection of patches
        self.patch_embedding = nn.Linear(patch_len, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(self.n_patches, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, pred_len)
        
        # Feature projections (multivariate)
        self.feature_projections = nn.ModuleList([
            nn.Linear(self.n_patches, self.n_patches) for _ in range(n_features)
        ])
        
    def forward(self, x):
        """
        Forward pass
        x: [batch_size, seq_len, n_features]
        Returns: [batch_size, pred_len, n_features] 
        """
        batch_size = x.shape[0]
        predictions = []
        
        # Process each feature independently
        for i in range(self.n_features):
            # Extract feature
            feature_data = x[:, :, i]  # [batch_size, seq_len]
            
            # Create patches
            patches = self.create_patches(feature_data)  # [batch_size, n_patches, patch_len]
            
            # Embed patches
            embedded = self.patch_embedding(patches)  # [batch_size, n_patches, d_model]
            
            # Add positional encoding
            embedded = embedded + self.pos_encoding.unsqueeze(0)
            
            # Apply transformer
            transformed = self.transformer(embedded)  # [batch_size, n_patches, d_model]
            
            # Global average pooling
            pooled = transformed.mean(dim=1)  # [batch_size, d_model]
            
            # Output projection
            pred = self.output_projection(pooled)  # [batch_size, pred_len]
            
            predictions.append(pred.unsqueeze(-1))
        
        # Concatenate predictions for all features
        output = torch.cat(predictions, dim=-1)  # [batch_size, pred_len, n_features]
        
        return output
    
    def create_patches(self, x):
        """Create patches from time series"""
        batch_size, seq_len = x.shape
        
        # Reshape to patches
        x_patches = x.reshape(batch_size, self.n_patches, self.patch_len)
        
        return x_patches
    
    def loss(self, predictions, targets):
        """Calculate MSE loss"""
        return nn.MSELoss()(predictions, targets)


def generate_sample_data(n_samples=1000, seq_len=336, n_features=7):
    """
    샘플 시계열 데이터 생성 (주식 데이터 시뮬레이션)
    """
    print(f"샘플 데이터 생성: {n_samples}개 샘플, {seq_len} 시퀀스 길이, {n_features} 특성")
    
    # Feature names (OHLCV + indicators)
    feature_names = ['open', 'high', 'low', 'close', 'volume', 'sma_20', 'rsi']
    
    data = []
    
    for i in range(n_samples):
        # 기본 가격 추세 (랜덤워크 + 트렌드)
        base_price = 100 + np.random.randn() * 10
        trend = np.random.randn() * 0.001
        
        # 가격 시계열 생성
        price_changes = np.random.randn(seq_len) * 0.02 + trend
        price_changes[0] = 0  # 첫 번째 값은 0으로 설정
        prices = base_price * (1 + np.cumsum(price_changes))
        
        # OHLC 데이터 생성
        opens = prices + np.random.randn(seq_len) * 0.5
        closes = prices + np.random.randn(seq_len) * 0.5
        highs = np.maximum(opens, closes) + np.abs(np.random.randn(seq_len) * 1.0)
        lows = np.minimum(opens, closes) - np.abs(np.random.randn(seq_len) * 1.0)
        
        # 볼륨 데이터
        volumes = np.abs(np.random.lognormal(mean=10, sigma=1, size=seq_len))
        
        # 기술적 지표 (단순 이동평균, RSI)
        sma_20 = np.convolve(closes, np.ones(20)/20, mode='same')
        
        # 간단한 RSI 시뮬레이션
        rsi = 50 + 30 * np.sin(np.linspace(0, 4*np.pi, seq_len)) + np.random.randn(seq_len) * 5
        rsi = np.clip(rsi, 0, 100)
        
        # 정규화 (0-1 스케일링)
        sample_data = np.column_stack([
            (opens - opens.min()) / (opens.max() - opens.min() + 1e-8),
            (highs - highs.min()) / (highs.max() - highs.min() + 1e-8), 
            (lows - lows.min()) / (lows.max() - lows.min() + 1e-8),
            (closes - closes.min()) / (closes.max() - closes.min() + 1e-8),
            (volumes - volumes.min()) / (volumes.max() - volumes.min() + 1e-8),
            (sma_20 - sma_20.min()) / (sma_20.max() - sma_20.min() + 1e-8),
            rsi / 100.0
        ])
        
        data.append(sample_data)
    
    return np.array(data), feature_names


def train_sample_model():
    """샘플 모델 학습"""
    print("🚀 PatchTST 샘플 모델 생성 시작...")
    
    # 설정
    config = {
        'seq_len': 256,  # 16의 배수로 조정
        'pred_len': 96, 
        'patch_len': 16,
        'n_features': 7,
        'd_model': 128,
        'n_heads': 8,
        'n_layers': 3,
        'dropout': 0.1,
        'learning_rate': 0.001,
        'epochs': 5,
        'batch_size': 32
    }
    
    # 데이터 생성
    data, feature_names = generate_sample_data(
        n_samples=200, 
        seq_len=config['seq_len'], 
        n_features=config['n_features']
    )
    
    # 학습/검증 분할
    split_idx = int(len(data) * 0.8)
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    # 타겟 생성 (다음 pred_len 시간 스텝 예측)
    train_X = train_data[:, :-config['pred_len'], :]
    train_y = train_data[:, -config['pred_len']:, :]
    
    val_X = val_data[:, :-config['pred_len'], :]  
    val_y = val_data[:, -config['pred_len']:, :]
    
    # 텐서 변환
    train_X = torch.FloatTensor(train_X)
    train_y = torch.FloatTensor(train_y)
    val_X = torch.FloatTensor(val_X)
    val_y = torch.FloatTensor(val_y)
    
    print(f"학습 데이터: {train_X.shape}, 검증 데이터: {val_X.shape}")
    
    # 모델 생성
    model = SimplePatchTST(**{k: v for k, v in config.items() if k not in ['learning_rate', 'epochs', 'batch_size']})
    
    # 옵티마이저
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # 학습
    print("학습 시작...")
    model.train()
    
    for epoch in range(config['epochs']):
        total_loss = 0
        
        # 배치별 학습  
        for i in range(0, len(train_X), config['batch_size']):
            batch_X = train_X[i:i+config['batch_size']]
            batch_y = train_y[i:i+config['batch_size']]
            
            optimizer.zero_grad()
            
            pred = model(batch_X)
            loss = model.loss(pred, batch_y)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # 검증
        model.eval()
        with torch.no_grad():
            val_pred = model(val_X)
            val_loss = model.loss(val_pred, val_y).item()
        model.train()
        
        avg_loss = total_loss / (len(train_X) // config['batch_size'] + 1)
        print(f"Epoch {epoch+1}/{config['epochs']} - Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # 최종 평가
    model.eval()
    with torch.no_grad():
        final_pred = model(val_X)
        final_loss = model.loss(final_pred, val_y).item()
        
        # 추가 메트릭 계산
        mae = torch.mean(torch.abs(final_pred - val_y)).item()
        mape = torch.mean(torch.abs((final_pred - val_y) / (val_y + 1e-8))).item() * 100
        
    metrics = {
        'final_val_loss': final_loss,
        'mae': mae,
        'mape': mape,
        'r2_score': 1 - (torch.sum((final_pred - val_y) ** 2) / torch.sum((val_y - torch.mean(val_y)) ** 2)).item()
    }
    
    print(f"최종 성능: Loss={final_loss:.4f}, MAE={mae:.4f}, MAPE={mape:.2f}%, R²={metrics['r2_score']:.4f}")
    
    # 모델과 메타데이터 반환
    model_info = {
        'model': model,
        'config': config,
        'metrics': metrics,
        'feature_names': feature_names,
        'sample_input': val_X[:1],  # 샘플 입력
        'sample_output': final_pred[:1],  # 샘플 출력
        'training_timestamp': datetime.now().isoformat()
    }
    
    return model_info


def save_model_locally(model_info, output_dir="models/sample_patchtst"):
    """모델을 로컬에 저장"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # PyTorch 모델 저장
    model_path = output_path / "model.pth"
    torch.save(model_info['model'].state_dict(), model_path)
    
    # 설정과 메타데이터 저장  
    config_path = output_path / "config.json"
    with open(config_path, 'w') as f:
        json.dump({
            'config': model_info['config'],
            'metrics': model_info['metrics'], 
            'feature_names': model_info['feature_names'],
            'training_timestamp': model_info['training_timestamp']
        }, f, indent=2)
    
    # 샘플 데이터 저장
    sample_path = output_path / "sample_data.npz"
    np.savez(sample_path, 
             input=model_info['sample_input'].numpy(),
             output=model_info['sample_output'].numpy())
    
    print(f"✅ 모델이 저장되었습니다: {output_path}")
    return output_path


def create_model_artifact():
    """MLflow 없이 모델 아티팩트 생성"""
    print("🎯 PatchTST 샘플 모델 생성 중...")
    
    # 모델 학습
    model_info = train_sample_model()
    
    # 로컬 저장
    model_path = save_model_locally(model_info)
    
    # 요약 정보 출력
    print("\n📊 모델 생성 완료!")
    print(f"모델 경로: {model_path}")
    print(f"최종 검증 손실: {model_info['metrics']['final_val_loss']:.4f}")
    print(f"MAE: {model_info['metrics']['mae']:.4f}")
    print(f"MAPE: {model_info['metrics']['mape']:.2f}%")
    print(f"R² Score: {model_info['metrics']['r2_score']:.4f}")
    
    return model_path, model_info


if __name__ == "__main__":
    try:
        model_path, model_info = create_model_artifact()
        print("✅ PatchTST 샘플 모델 생성 성공!")
        
    except Exception as e:
        print(f"❌ 모델 생성 실패: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)