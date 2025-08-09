from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple, Union
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path


class BaseDataset(Dataset, ABC):
    """모든 데이터셋의 기본 추상 클래스"""
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """설정과 모드를 받아 데이터셋 초기화"""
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
        """데이터를 메모리로 로드하는 추상 메서드"""
        pass
    
    @abstractmethod
    def _preprocess(self):
        """데이터 전처리를 수행하는 추상 메서드"""
        pass
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """인덱스에 해당하는 샘플을 반환"""
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """데이터셋의 전체 크기를 반환"""
        pass
    
    def get_feature_names(self) -> List[str]:
        """데이터셋의 특징 이름 목록을 반환"""
        return getattr(self, 'feature_names', [])
    
    def get_statistics(self) -> Dict[str, Any]:
        """데이터셋의 통계 정보를 딕셔너리로 반환"""
        return {
            'size': len(self),
            'mode': self.mode,
            'features': len(self.get_feature_names()),
            'cache_enabled': self.cache_enabled
        }
    
    def clear_cache(self):
        """메모리 캐시를 초기화"""
        if self._cache is not None:
            self._cache.clear()


class TimeSeriesDataset(BaseDataset):
    """시계열 데이터 처리를 위한 데이터셋 클래스"""
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """시계열 관련 설정을 초기화"""
        self.sequence_length = config.get('sequence_length', 60)
        self.prediction_length = config.get('prediction_length', 1)
        self.stride = config.get('stride', 1)
        super().__init__(config, mode)
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """시계열 데이터를 입력 시퀀스와 타겟으로 분할"""
        sequences = []
        targets = []
        
        for i in range(0, len(data) - self.sequence_length - self.prediction_length + 1, self.stride):
            seq = data[i:i + self.sequence_length]
            target = data[i + self.sequence_length:i + self.sequence_length + self.prediction_length]
            sequences.append(seq)
            targets.append(target)
            
        return np.array(sequences), np.array(targets)


class TabularDataset(BaseDataset):
    """테이블 형태 데이터 처리를 위한 데이터셋 클래스"""
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """테이블 데이터 관련 설정을 초기화"""
        self.target_column = config.get('target_column', 'target')
        self.feature_columns = config.get('feature_columns', None)
        super().__init__(config, mode)
    
    def _split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """데이터프레임을 특징과 타겟으로 분리"""
        if self.feature_columns is None:
            self.feature_columns = [col for col in df.columns if col != self.target_column]
        
        X = df[self.feature_columns]
        y = df[self.target_column] if self.target_column in df.columns else None
        
        return X, y