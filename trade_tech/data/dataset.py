import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path

from ...common.base.dataset import TimeSeriesDataset
from ...common.data.preprocessor import TimeSeriesPreprocessor
from ...common.data.augmentation import TimeSeriesAugmenter
from ...common.data.cache import DataCache
from ...common.utils.registry import register_dataset


@register_dataset('tech_timeseries', 
                 data_type='time_series',
                 features=['open', 'high', 'low', 'close', 'volume'])
class TechTimeSeriesDataset(TimeSeriesDataset):
    """기술적 분석을 위한 시계열 데이터셋"""
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """내부 헬퍼 메서드"""
        self.symbol = config.get('symbol', 'default')
        self.use_technical_indicators = config.get('use_technical_indicators', True)
        self.augmentation_enabled = config.get('augmentation_enabled', False)
        
        # 전처리기 및 증강기 초기화
        self.preprocessor = TimeSeriesPreprocessor(config)
        if self.augmentation_enabled and mode == 'train':
            self.augmenter = TimeSeriesAugmenter(config)
        else:
            self.augmenter = None
            
        super().__init__(config, mode)
        
    def _load_data(self):
        """데이터 로드"""
        # 데이터 경로 설정
        data_file = self.data_path / f"{self.symbol}_{self.mode}.csv"
        
        if data_file.exists():
            # CSV 파일에서 로드
            self.raw_data = pd.read_csv(data_file, index_col=0, parse_dates=True)
        else:
            # 캐시 또는 API에서 로드
            cache = DataCache()
            cache_key = f"{self.symbol}_{self.mode}_data"
            
            self.raw_data = cache.get_or_compute(
                cache_key,
                lambda: self._fetch_data_from_source(),
                ttl=86400  # 24시간 캐시
            )
            
        # 기본 검증
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = set(required_columns) - set(self.raw_data.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
            
    def _fetch_data_from_source(self) -> pd.DataFrame:
        """데이터 소스에서 데이터 가져오기"""
        from ...common.data.loader import UniversalDataLoader
        
        loader = UniversalDataLoader()
        
        # Yahoo Finance에서 데이터 로드
        data = loader.load(
            'yahoo',
            ticker=self.symbol,
            start_date=self.config.get('start_date'),
            end_date=self.config.get('end_date'),
            interval=self.config.get('interval', '1d')
        )
        
        return data
        
    def _preprocess(self):
        """데이터 전처리"""
        # 기술 지표 추가
        if self.use_technical_indicators:
            self.processed_data = self.preprocessor.add_technical_indicators(self.raw_data)
        else:
            self.processed_data = self.raw_data.copy()
            
        # 결측치 처리
        self.processed_data = self.processed_data.fillna(method='ffill').fillna(method='bfill')
        
        # 스케일링
        if self.config.get('scaling', True):
            self.processed_data = self.preprocessor.fit_transform(self.processed_data)
            
        # 특징 선택
        self.feature_names = self._select_features()
        self.features = self.processed_data[self.feature_names].values
        
        # 타겟 설정
        self.target_column = self.config.get('target_column', 'Close')
        self.targets = self.processed_data[self.target_column].values
        
        # 시퀀스 생성
        self.sequences, self.sequence_targets = self._create_sequences(self.features)
        
    def _select_features(self) -> List[str]:
        """사용할 특징 선택"""
        # 기본 OHLCV
        features = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # 기술 지표
        if self.use_technical_indicators:
            # 이동평균
            ma_windows = [5, 10, 20, 50]
            features.extend([f'MA_{w}' for w in ma_windows if f'MA_{w}' in self.processed_data.columns])
            
            # 기타 지표
            indicators = ['RSI', 'MACD', 'MACD_signal', 'BB_upper', 'BB_lower']
            features.extend([ind for ind in indicators if ind in self.processed_data.columns])
            
        # 설정에서 지정한 추가 특징
        additional_features = self.config.get('additional_features', [])
        features.extend([f for f in additional_features if f in self.processed_data.columns])
        
        # 중복 제거 및 순서 유지
        seen = set()
        unique_features = []
        for f in features:
            if f not in seen and f in self.processed_data.columns:
                seen.add(f)
                unique_features.append(f)
                
        return unique_features
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """단일 샘플 반환"""
        # 시퀀스와 타겟
        sequence = self.sequences[idx]
        target = self.sequence_targets[idx]
        
        # 캐시 확인
        if self.cache_enabled and idx in self._cache:
            return self._cache[idx]
            
        # 증강 적용
        if self.augmenter:
            sequence = self.augmenter.augment(sequence)
            
        # 텐서로 변환
        sample = {
            'sequence': torch.FloatTensor(sequence),
            'target': torch.FloatTensor(target),
            'index': idx
        }
        
        # 추가 정보
        if self.config.get('return_timestamps', False):
            # 시간 정보 추가
            start_idx = idx * self.stride
            end_idx = start_idx + self.sequence_length
            sample['timestamp'] = self.processed_data.index[end_idx - 1]
            
        # 캐시 저장
        if self.cache_enabled:
            self._cache[idx] = sample
            
        return sample
        
    def __len__(self) -> int:
        """데이터셋 크기"""
        return len(self.sequences)
        
    def get_scaler(self):
        """스케일러 반환 (역변환용)"""
        return self.preprocessor.scalers.get('main', None)
        
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """스케일링 역변환"""
        return self.preprocessor.inverse_transform(
            pd.DataFrame(data, columns=self.feature_names)
        ).values


class MultiSymbolDataset(Dataset):
    """여러 종목을 포함하는 데이터셋"""
    
    def __init__(self, symbols: List[str], config: Dict[str, Any], mode: str = 'train'):
        """내부 헬퍼 메서드"""
        self.symbols = symbols
        self.config = config
        self.mode = mode
        
        # 각 종목별 데이터셋 생성
        self.datasets = {}
        self.cumulative_sizes = [0]
        
        for symbol in symbols:
            symbol_config = config.copy()
            symbol_config['symbol'] = symbol
            
            dataset = TechTimeSeriesDataset(symbol_config, mode)
            self.datasets[symbol] = dataset
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + len(dataset))
            
        self.total_size = self.cumulative_sizes[-1]
        
    def __len__(self) -> int:
        """내부 헬퍼 메서드"""
        return self.total_size
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """전체 인덱스를 종목별 인덱스로 매핑"""
        # 어느 종목의 데이터인지 찾기
        dataset_idx = 0
        for i in range(len(self.cumulative_sizes) - 1):
            if self.cumulative_sizes[i] <= idx < self.cumulative_sizes[i + 1]:
                dataset_idx = i
                break
                
        # 해당 종목의 로컬 인덱스
        local_idx = idx - self.cumulative_sizes[dataset_idx]
        symbol = self.symbols[dataset_idx]
        
        # 데이터 가져오기
        sample = self.datasets[symbol][local_idx]
        sample['symbol'] = symbol
        
        return sample


class StreamingDataset:
    """실시간 스트리밍 데이터를 위한 데이터셋"""
    
    def __init__(self, 
        """내부 헬퍼 메서드"""
                 symbol: str,
                 sequence_length: int,
                 features: List[str],
                 preprocessor: Optional[TimeSeriesPreprocessor] = None):
        self.symbol = symbol
        self.sequence_length = sequence_length
        self.features = features
        self.preprocessor = preprocessor
        
        # 버퍼 초기화
        self.buffer = pd.DataFrame(columns=features)
        self.max_buffer_size = sequence_length * 2
        
    def update(self, new_data: Dict[str, float]):
        """새 데이터 포인트 추가"""
        # DataFrame에 추가
        new_row = pd.DataFrame([new_data], index=[pd.Timestamp.now()])
        self.buffer = pd.concat([self.buffer, new_row])
        
        # 버퍼 크기 제한
        if len(self.buffer) > self.max_buffer_size:
            self.buffer = self.buffer.iloc[-self.max_buffer_size:]
            
    def get_latest_sequence(self) -> Optional[torch.Tensor]:
        """최신 시퀀스 반환"""
        if len(self.buffer) < self.sequence_length:
            return None
            
        # 최근 시퀀스 추출
        sequence = self.buffer.iloc[-self.sequence_length:][self.features].values
        
        # 전처리
        if self.preprocessor:
            sequence_df = pd.DataFrame(sequence, columns=self.features)
            sequence = self.preprocessor.transform(sequence_df).values
            
        return torch.FloatTensor(sequence).unsqueeze(0)  # [1, seq_len, features]
        
    def clear(self):
        """버퍼 초기화"""
        self.buffer = pd.DataFrame(columns=self.features)