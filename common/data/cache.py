from typing import Dict, Any, Optional, Union, Callable
import pickle
import json
import hashlib
from pathlib import Path
import time
from datetime import datetime, timedelta
import logging
import functools
import pandas as pd
import numpy as np
import redis
from abc import ABC, abstractmethod


class CacheBackend(ABC):
    """캐시 백엔드 추상 클래스"""
    
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값 조회"""
        pass
    
    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """캐시에 값 저장"""
        pass
    
    @abstractmethod
    def delete(self, key: str):
        """캐시에서 값 삭제"""
        pass
    
    @abstractmethod
    def exists(self, key: str) -> bool:
        """키 존재 여부 확인"""
        pass
    
    @abstractmethod
    def clear(self):
        """전체 캐시 삭제"""
        pass


class FileCache(CacheBackend):
    """파일 기반 캐시"""
    
    def __init__(self, cache_dir: Union[str, Path] = './cache'):
        """내부 헬퍼 메서드"""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.cache_dir / '.metadata.json'
        self.metadata = self._load_metadata()
        
    def _load_metadata(self) -> Dict[str, Any]:
        """메타데이터 로드"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """메타데이터 저장"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f)
    
    def _get_cache_path(self, key: str) -> Path:
        """캐시 파일 경로 생성"""
        # 키를 해시하여 파일명 생성
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.pkl"
    
    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값 조회"""
        # TTL 확인
        if key in self.metadata:
            expire_time = self.metadata[key].get('expire_time')
            if expire_time and datetime.fromisoformat(expire_time) < datetime.now():
                self.delete(key)
                return None
                
        cache_path = self._get_cache_path(key)
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logging.warning(f"Failed to load cache for key {key}: {e}")
                self.delete(key)
        return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """캐시에 값 저장"""
        cache_path = self._get_cache_path(key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(value, f)
                
            # 메타데이터 업데이트
            self.metadata[key] = {
                'created_at': datetime.now().isoformat(),
                'file': cache_path.name
            }
            
            if ttl:
                expire_time = datetime.now() + timedelta(seconds=ttl)
                self.metadata[key]['expire_time'] = expire_time.isoformat()
                
            self._save_metadata()
            
        except Exception as e:
            logging.error(f"Failed to cache value for key {key}: {e}")
            
    def delete(self, key: str):
        """캐시에서 값 삭제"""
        cache_path = self._get_cache_path(key)
        if cache_path.exists():
            cache_path.unlink()
            
        if key in self.metadata:
            del self.metadata[key]
            self._save_metadata()
            
    def exists(self, key: str) -> bool:
        """키 존재 여부 확인"""
        return self.get(key) is not None
    
    def clear(self):
        """전체 캐시 삭제"""
        for cache_file in self.cache_dir.glob("*.pkl"):
            cache_file.unlink()
        self.metadata = {}
        self._save_metadata()


class RedisCache(CacheBackend):
    """Redis 기반 캐시"""
    
    def __init__(self, host: str = 'localhost', port: int = 6379, 
        """내부 헬퍼 메서드"""
                 db: int = 0, password: Optional[str] = None):
        try:
            self.client = redis.Redis(host=host, port=port, db=db, 
                                    password=password, decode_responses=False)
            self.client.ping()
        except Exception as e:
            logging.warning(f"Redis connection failed: {e}. Using file cache as fallback.")
            raise
            
    def get(self, key: str) -> Optional[Any]:
        """캐시에서 값 조회"""
        try:
            value = self.client.get(key)
            if value:
                return pickle.loads(value)
        except Exception as e:
            logging.warning(f"Failed to get value from Redis for key {key}: {e}")
        return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """캐시에 값 저장"""
        try:
            serialized = pickle.dumps(value)
            if ttl:
                self.client.setex(key, ttl, serialized)
            else:
                self.client.set(key, serialized)
        except Exception as e:
            logging.error(f"Failed to set value in Redis for key {key}: {e}")
            
    def delete(self, key: str):
        """캐시에서 값 삭제"""
        self.client.delete(key)
        
    def exists(self, key: str) -> bool:
        """키 존재 여부 확인"""
        return bool(self.client.exists(key))
    
    def clear(self):
        """전체 캐시 삭제"""
        self.client.flushdb()


class DataCache:
    """데이터 캐싱을 위한 고수준 인터페이스"""
    
    def __init__(self, backend: Optional[CacheBackend] = None,
        """내부 헬퍼 메서드"""
                 config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # 백엔드 설정
        if backend:
            self.backend = backend
        else:
            # Redis 시도, 실패 시 파일 캐시 사용
            try:
                if self.config.get('use_redis', False):
                    self.backend = RedisCache(**self.config.get('redis_config', {}))
                else:
                    raise Exception("Redis disabled")
            except:
                self.backend = FileCache(self.config.get('cache_dir', './cache'))
                
        # 캐시 통계
        self.stats = {
            'hits': 0,
            'misses': 0,
            'sets': 0
        }
        
    def get_or_compute(self, key: str, compute_fn: Callable, 
                      ttl: Optional[int] = None, force_refresh: bool = False) -> Any:
        """캐시에서 조회하거나 계산 후 저장"""
        if not force_refresh:
            value = self.backend.get(key)
            if value is not None:
                self.stats['hits'] += 1
                logging.debug(f"Cache hit for key: {key}")
                return value
                
        # 캐시 미스 - 계산 수행
        self.stats['misses'] += 1
        logging.debug(f"Cache miss for key: {key}")
        
        value = compute_fn()
        self.backend.set(key, value, ttl)
        self.stats['sets'] += 1
        
        return value
    
    def cache_dataframe(self, key: str, df: pd.DataFrame, ttl: Optional[int] = None):
        """DataFrame 캐싱 (최적화된 저장)"""
        # Parquet 형식으로 직렬화 (더 효율적)
        buffer = df.to_parquet()
        self.backend.set(f"df_{key}", buffer, ttl)
        
    def get_dataframe(self, key: str) -> Optional[pd.DataFrame]:
        """캐시된 DataFrame 조회"""
        buffer = self.backend.get(f"df_{key}")
        if buffer:
            return pd.read_parquet(buffer)
        return None
    
    def cache_numpy(self, key: str, arr: np.ndarray, ttl: Optional[int] = None):
        """NumPy 배열 캐싱"""
        # 메타데이터와 함께 저장
        data = {
            'array': arr,
            'dtype': str(arr.dtype),
            'shape': arr.shape
        }
        self.backend.set(f"np_{key}", data, ttl)
        
    def get_numpy(self, key: str) -> Optional[np.ndarray]:
        """캐시된 NumPy 배열 조회"""
        data = self.backend.get(f"np_{key}")
        if data:
            return data['array']
        return None
    
    def invalidate_pattern(self, pattern: str):
        """패턴에 맞는 캐시 삭제"""
        # 파일 캐시의 경우 패턴 매칭
        if isinstance(self.backend, FileCache):
            for key in list(self.backend.metadata.keys()):
                if pattern in key:
                    self.backend.delete(key)
                    
    def get_stats(self) -> Dict[str, Any]:
        """캐시 통계 반환"""
        total = self.stats['hits'] + self.stats['misses']
        hit_rate = self.stats['hits'] / total if total > 0 else 0
        
        return {
            **self.stats,
            'hit_rate': hit_rate,
            'total_requests': total
        }


def cached(ttl: Optional[int] = None, key_prefix: str = ''):
    """함수 결과를 캐싱하는 데코레이터"""
    def decorator(func):
        """decorator 함수"""
        # 전역 캐시 인스턴스 (필요 시 설정 가능)
        cache = DataCache()
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """wrapper 함수"""
            # 캐시 키 생성
            cache_key = f"{key_prefix}{func.__name__}"
            if args:
                cache_key += f"_{hashlib.md5(str(args).encode()).hexdigest()[:8]}"
            if kwargs:
                cache_key += f"_{hashlib.md5(str(sorted(kwargs.items())).encode()).hexdigest()[:8]}"
                
            return cache.get_or_compute(cache_key, lambda: func(*args, **kwargs), ttl)
            
        return wrapper
    return decorator