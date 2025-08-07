from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple, Union
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path


class BaseDataset(Dataset, ABC):
    """
    모든 데이터셋의 기본 추상 클래스
    시계열, 포트폴리오, 펀더멘탈 데이터 모두 이 클래스를 상속
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Args:
            config: 데이터셋 설정
            mode: 'train', 'val', 'test' 중 하나
        """
        self.config = config
        self.mode = mode
        self.data_path = Path(config.get('data_path', './data'))
        self.cache_enabled = config.get('cache_enabled', True)
        self._cache = {} if self.cache_enabled else None
        
        # 데이터 로드 및 전처리
        self._load_data()
        self._preprocess()
        
    @abstractmethod
    def _load_data(self):
        """데이터를 메모리로 로드"""
        pass
    
    @abstractmethod
    def _preprocess(self):
        """데이터 전처리 (정규화, 특징 추출 등)"""
        pass
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """단일 샘플 반환"""
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """데이터셋 크기 반환"""
        pass
    
    def get_feature_names(self) -> List[str]:
        """특징 이름 목록 반환"""
        return getattr(self, 'feature_names', [])
    
    def get_statistics(self) -> Dict[str, Any]:
        """데이터셋 통계 정보 반환"""
        return {
            'size': len(self),
            'mode': self.mode,
            'features': len(self.get_feature_names()),
            'cache_enabled': self.cache_enabled
        }
    
    def clear_cache(self):
        """캐시 초기화"""
        if self._cache is not None:
            self._cache.clear()


class TimeSeriesDataset(BaseDataset):
    """시계열 데이터를 위한 기본 데이터셋"""
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        self.sequence_length = config.get('sequence_length', 60)
        self.prediction_length = config.get('prediction_length', 1)
        self.stride = config.get('stride', 1)
        super().__init__(config, mode)
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """시계열 데이터를 시퀀스로 변환"""
        sequences = []
        targets = []
        
        for i in range(0, len(data) - self.sequence_length - self.prediction_length + 1, self.stride):
            seq = data[i:i + self.sequence_length]
            target = data[i + self.sequence_length:i + self.sequence_length + self.prediction_length]
            sequences.append(seq)
            targets.append(target)
            
        return np.array(sequences), np.array(targets)


class TabularDataset(BaseDataset):
    """테이블 형태 데이터를 위한 기본 데이터셋"""
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        self.target_column = config.get('target_column', 'target')
        self.feature_columns = config.get('feature_columns', None)
        super().__init__(config, mode)
    
    def _split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """특징과 타겟 분리"""
        if self.feature_columns is None:
            self.feature_columns = [col for col in df.columns if col != self.target_column]
        
        X = df[self.feature_columns]
        y = df[self.target_column] if self.target_column in df.columns else None
        
        return X, y