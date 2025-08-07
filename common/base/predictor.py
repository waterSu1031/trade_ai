from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime


class BasePredictor(ABC):
    """
    모든 예측/추론 로직의 기본 추상 클래스
    실시간 거래에서 사용할 수 있도록 설계
    """
    
    def __init__(self, 
                 model: nn.Module,
                 config: Optional[Dict[str, Any]] = None,
                 model_path: Optional[Path] = None):
        """
        Args:
            model: 예측에 사용할 모델
            config: 예측 설정
            model_path: 사전 학습된 모델 경로
        """
        self.model = model
        self.config = config or {}
        self.device = torch.device(self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
        # 모델을 디바이스로 이동
        self.model.to(self.device)
        self.model.eval()
        
        # 사전 학습된 모델 로드
        if model_path:
            self.load_model(model_path)
            
        # 예측 기록
        self.prediction_history = []
        
        # 전처리/후처리 설정
        self.preprocessing_params = self.config.get('preprocessing', {})
        self.postprocessing_params = self.config.get('postprocessing', {})
        
    @abstractmethod
    def preprocess(self, data: Union[np.ndarray, pd.DataFrame, Dict]) -> torch.Tensor:
        """입력 데이터 전처리"""
        pass
    
    @abstractmethod
    def postprocess(self, predictions: torch.Tensor) -> Union[np.ndarray, pd.DataFrame, Dict]:
        """모델 출력 후처리"""
        pass
    
    def predict(self, data: Union[np.ndarray, pd.DataFrame, Dict], 
                return_confidence: bool = False) -> Union[Any, Tuple[Any, float]]:
        """
        단일 샘플 또는 배치 예측
        
        Args:
            data: 입력 데이터
            return_confidence: 신뢰도 점수 반환 여부
            
        Returns:
            예측 결과 (옵션: 신뢰도 포함)
        """
        # 전처리
        processed_data = self.preprocess(data)
        
        # GPU로 이동
        if not isinstance(processed_data, torch.Tensor):
            processed_data = torch.tensor(processed_data, dtype=torch.float32)
        processed_data = processed_data.to(self.device)
        
        # 배치 차원 추가 (필요한 경우)
        if processed_data.dim() == 1:
            processed_data = processed_data.unsqueeze(0)
        
        # 예측
        with torch.no_grad():
            predictions = self.model(processed_data)
            
        # 신뢰도 계산 (모델이 지원하는 경우)
        confidence = None
        if return_confidence and hasattr(self.model, 'get_confidence'):
            confidence = self.model.get_confidence(predictions)
            
        # 후처리
        results = self.postprocess(predictions)
        
        # 예측 기록 저장
        self._save_prediction_history(data, results, confidence)
        
        if return_confidence and confidence is not None:
            return results, confidence
        return results
    
    def predict_batch(self, dataloader: DataLoader) -> List[Any]:
        """데이터로더를 사용한 배치 예측"""
        all_predictions = []
        
        with torch.no_grad():
            for batch in dataloader:
                # 데이터 추출
                if isinstance(batch, dict):
                    data = batch['data']
                else:
                    data = batch[0] if isinstance(batch, (list, tuple)) else batch
                    
                # GPU로 이동
                data = data.to(self.device)
                
                # 예측
                predictions = self.model(data)
                
                # 후처리 및 저장
                processed = self.postprocess(predictions)
                all_predictions.extend(processed)
                
        return all_predictions
    
    def predict_streaming(self, data_stream):
        """실시간 스트리밍 데이터 예측"""
        for data in data_stream:
            yield self.predict(data)
    
    def load_model(self, path: Path):
        """사전 학습된 모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        
    def _save_prediction_history(self, input_data: Any, prediction: Any, 
                                 confidence: Optional[float] = None):
        """예측 기록 저장"""
        record = {
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction,
            'confidence': confidence
        }
        
        # 입력 데이터 크기가 작은 경우만 저장
        if hasattr(input_data, 'shape'):
            if np.prod(input_data.shape) < 1000:  # 임계값
                record['input'] = input_data
                
        self.prediction_history.append(record)
        
        # 메모리 관리: 최대 기록 수 제한
        max_history = self.config.get('max_prediction_history', 1000)
        if len(self.prediction_history) > max_history:
            self.prediction_history = self.prediction_history[-max_history:]
    
    def get_prediction_stats(self) -> Dict[str, Any]:
        """예측 통계 반환"""
        if not self.prediction_history:
            return {}
            
        return {
            'total_predictions': len(self.prediction_history),
            'last_prediction_time': self.prediction_history[-1]['timestamp'],
            'average_confidence': np.mean([
                p['confidence'] for p in self.prediction_history 
                if p.get('confidence') is not None
            ]) if any(p.get('confidence') for p in self.prediction_history) else None
        }
    
    def export_predictions(self, path: Path):
        """예측 기록 내보내기"""
        with open(path, 'w') as f:
            json.dump(self.prediction_history, f, indent=2, default=str)