from typing import Dict, Any, Optional, List, Union, Tuple
import pandas as pd
import numpy as np
from pathlib import Path
import json
import pickle
from abc import ABC, abstractmethod
import yfinance as yf
from datetime import datetime, timedelta
import logging


class DataLoader(ABC):
    """데이터 로드를 위한 기본 클래스"""
    
    @abstractmethod
    def load(self, **kwargs) -> Union[pd.DataFrame, np.ndarray, Dict]:
        """데이터 로드 메서드"""
        pass


class CSVLoader(DataLoader):
    """CSV 파일 로더"""
    
    def load(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """CSV 파일을 DataFrame으로 로드"""
        return pd.read_csv(file_path, **kwargs)


class ParquetLoader(DataLoader):
    """Parquet 파일 로더"""
    
    def load(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Parquet 파일을 DataFrame으로 로드"""
        return pd.read_parquet(file_path, **kwargs)


class JSONLoader(DataLoader):
    """JSON 파일 로더"""
    
    def load(self, file_path: Union[str, Path], **kwargs) -> Union[Dict, List]:
        """JSON 파일 로드"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)


class PickleLoader(DataLoader):
    """Pickle 파일 로더"""
    
    def load(self, file_path: Union[str, Path], **kwargs) -> Any:
        """Pickle 파일 로드"""
        with open(file_path, 'rb') as f:
            return pickle.load(f)


class YahooFinanceLoader(DataLoader):
    """Yahoo Finance 데이터 로더"""
    
    def load(self, 
             ticker: Union[str, List[str]], 
             start_date: Optional[str] = None,
             end_date: Optional[str] = None,
             interval: str = '1d',
             **kwargs) -> pd.DataFrame:
        """
        Yahoo Finance에서 주가 데이터 로드
        
        Args:
            ticker: 종목 코드 (단일 또는 리스트)
            start_date: 시작 날짜 (YYYY-MM-DD)
            end_date: 종료 날짜 (YYYY-MM-DD)
            interval: 데이터 간격 (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
        """
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
            
        try:
            if isinstance(ticker, str):
                data = yf.download(ticker, start=start_date, end=end_date, 
                                 interval=interval, progress=False, **kwargs)
            else:
                # 여러 종목
                data = yf.download(ticker, start=start_date, end=end_date,
                                 interval=interval, group_by='ticker', 
                                 progress=False, **kwargs)
            return data
        except Exception as e:
            logging.error(f"Error loading data from Yahoo Finance: {e}")
            raise


class DataLoaderFactory:
    """데이터 로더 팩토리 클래스"""
    
    _loaders = {
        '.csv': CSVLoader,
        '.parquet': ParquetLoader,
        '.json': JSONLoader,
        '.pkl': PickleLoader,
        '.pickle': PickleLoader,
        'yahoo': YahooFinanceLoader
    }
    
    @classmethod
    def create_loader(cls, source: Union[str, Path]) -> DataLoader:
        """소스에 따라 적절한 로더 생성"""
        if isinstance(source, str) and source.lower() == 'yahoo':
            return cls._loaders['yahoo']()
            
        path = Path(source)
        extension = path.suffix.lower()
        
        if extension not in cls._loaders:
            raise ValueError(f"Unsupported file type: {extension}")
            
        return cls._loaders[extension]()
    
    @classmethod
    def register_loader(cls, extension: str, loader_class: type):
        """새로운 로더 등록"""
        cls._loaders[extension] = loader_class


class UniversalDataLoader:
    """범용 데이터 로더 - 다양한 소스에서 데이터 로드"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """설정을 받아 범용 데이터 로더를 초기화"""
        self.config = config or {}
        self.cache_dir = Path(self.config.get('cache_dir', './cache'))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = self.config.get('use_cache', True)
        
    def load(self, 
             source: Union[str, Path],
             cache_key: Optional[str] = None,
             force_reload: bool = False,
             **kwargs) -> Union[pd.DataFrame, np.ndarray, Dict]:
        """
        다양한 소스에서 데이터 로드
        
        Args:
            source: 데이터 소스 (파일 경로 또는 'yahoo' 등)
            cache_key: 캐시 키
            force_reload: 캐시 무시하고 강제 리로드
            **kwargs: 로더별 추가 인자
        """
        # 캐시 확인
        if self.use_cache and cache_key and not force_reload:
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                logging.info(f"Loaded data from cache: {cache_key}")
                return cached_data
                
        # 데이터 로드
        loader = DataLoaderFactory.create_loader(source)
        data = loader.load(**kwargs) if source.lower() == 'yahoo' else loader.load(source, **kwargs)
        
        # 캐시 저장
        if self.use_cache and cache_key:
            self._save_to_cache(cache_key, data)
            
        return data
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """캐시 파일 경로 생성"""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def _load_from_cache(self, cache_key: str) -> Optional[Any]:
        """캐시에서 데이터 로드"""
        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logging.warning(f"Failed to load cache {cache_key}: {e}")
        return None
    
    def _save_to_cache(self, cache_key: str, data: Any):
        """데이터를 캐시에 저장"""
        cache_path = self._get_cache_path(cache_key)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logging.info(f"Saved data to cache: {cache_key}")
        except Exception as e:
            logging.warning(f"Failed to save cache {cache_key}: {e}")
    
    def clear_cache(self, cache_key: Optional[str] = None):
        """캐시 삭제"""
        if cache_key:
            cache_path = self._get_cache_path(cache_key)
            if cache_path.exists():
                cache_path.unlink()
        else:
            # 전체 캐시 삭제
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()