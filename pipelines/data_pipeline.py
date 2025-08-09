"""
데이터 파이프라인
데이터 수집, 전처리, 특징 생성을 담당
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import yfinance as yf
from datetime import datetime, timedelta
import logging
import json
import redis
from dataclasses import dataclass
import hashlib


@dataclass
class DataConfig:
    """데이터 파이프라인 설정"""
    symbol: str
    start_date: str
    end_date: str
    interval: str = '1d'  # 1m, 5m, 15m, 30m, 1h, 1d, 1wk, 1mo
    features: List[str] = None
    cache_enabled: bool = True
    cache_ttl: int = 3600  # seconds
    
    def __post_init__(self):
        """내부 헬퍼 메서드"""
        if self.features is None:
            self.features = ['Open', 'High', 'Low', 'Close', 'Volume']


class DataPipeline:
    """데이터 수집 및 전처리 파이프라인"""
    
    def __init__(self, config: DataConfig, redis_client: Optional[redis.Redis] = None):
        """내부 헬퍼 메서드"""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Redis 캐시 설정
        if redis_client:
            self.redis_client = redis_client
        elif config.cache_enabled:
            try:
                self.redis_client = redis.Redis(
                    host='localhost',
                    port=6379,
                    db=0,
                    decode_responses=False
                )
                self.redis_client.ping()
            except:
                self.logger.warning("Redis not available, disabling cache")
                self.redis_client = None
        else:
            self.redis_client = None
    
    def _get_cache_key(self, prefix: str) -> str:
        """캐시 키 생성"""
        key_data = f"{prefix}:{self.config.symbol}:{self.config.start_date}:{self.config.end_date}:{self.config.interval}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _get_from_cache(self, key: str) -> Optional[pd.DataFrame]:
        """캐시에서 데이터 조회"""
        if not self.redis_client:
            return None
        
        try:
            data = self.redis_client.get(key)
            if data:
                df = pd.read_json(data)
                self.logger.info(f"Cache hit for key: {key}")
                return df
        except Exception as e:
            self.logger.error(f"Cache read error: {e}")
        
        return None
    
    def _save_to_cache(self, key: str, df: pd.DataFrame):
        """캐시에 데이터 저장"""
        if not self.redis_client:
            return
        
        try:
            json_data = df.to_json(date_format='iso')
            self.redis_client.setex(key, self.config.cache_ttl, json_data)
            self.logger.info(f"Saved to cache with key: {key}")
        except Exception as e:
            self.logger.error(f"Cache write error: {e}")
    
    def fetch_raw_data(self) -> pd.DataFrame:
        """원시 데이터 수집"""
        # 캐시 확인
        cache_key = self._get_cache_key("raw")
        cached_data = self._get_from_cache(cache_key)
        if cached_data is not None:
            return cached_data
        
        # Yahoo Finance에서 데이터 수집
        self.logger.info(f"Fetching data for {self.config.symbol} from {self.config.start_date} to {self.config.end_date}")
        
        ticker = yf.Ticker(self.config.symbol)
        df = ticker.history(
            start=self.config.start_date,
            end=self.config.end_date,
            interval=self.config.interval
        )
        
        if df.empty:
            raise ValueError(f"No data found for {self.config.symbol}")
        
        # 캐시 저장
        self._save_to_cache(cache_key, df)
        
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """기술적 지표 추가"""
        # 이동평균
        for period in [5, 10, 20, 50]:
            df[f'MA_{period}'] = df['Close'].rolling(window=period).mean()
            df[f'Volume_MA_{period}'] = df['Volume'].rolling(window=period).mean()
        
        # RSI
        df['RSI'] = self._calculate_rsi(df['Close'])
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_diff'] = df['MACD'] - df['MACD_signal']
        
        # Bollinger Bands
        rolling_mean = df['Close'].rolling(window=20).mean()
        rolling_std = df['Close'].rolling(window=20).std()
        df['BB_upper'] = rolling_mean + (rolling_std * 2)
        df['BB_lower'] = rolling_mean - (rolling_std * 2)
        df['BB_width'] = df['BB_upper'] - df['BB_lower']
        df['BB_position'] = (df['Close'] - df['BB_lower']) / df['BB_width']
        
        # 변동성
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['Volatility'] = df['Returns'].rolling(window=20).std()
        
        # 거래량 지표
        df['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
        df['VWAP'] = (df['Close'] * df['Volume']).cumsum() / df['Volume'].cumsum()
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """RSI 계산"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """특징 생성"""
        # 가격 변화율
        for period in [1, 5, 10, 20]:
            df[f'Return_{period}d'] = df['Close'].pct_change(period)
        
        # 고저 범위
        df['High_Low_Ratio'] = (df['High'] - df['Low']) / df['Close']
        df['Close_Open_Ratio'] = (df['Close'] - df['Open']) / df['Open']
        
        # 시간 특징 (일간 데이터인 경우)
        if self.config.interval in ['1d', '1wk', '1mo']:
            df['DayOfWeek'] = df.index.dayofweek
            df['Month'] = df.index.month
            df['Quarter'] = df.index.quarter
        
        # 추세 지표
        df['Trend'] = np.where(df['Close'] > df['Close'].shift(1), 1, -1)
        df['Trend_Strength'] = abs(df['Returns'])
        
        # 지지/저항 레벨
        df['Resistance'] = df['High'].rolling(window=20).max()
        df['Support'] = df['Low'].rolling(window=20).min()
        df['Support_Resistance_Ratio'] = (df['Close'] - df['Support']) / (df['Resistance'] - df['Support'])
        
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """데이터 정제"""
        # NaN 처리 (pandas 2.0+ 호환)
        df = df.ffill().bfill()
        
        # 무한값 처리
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        # 이상치 처리 (IQR 방법)
        for col in df.select_dtypes(include=[np.number]).columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            df[col] = df[col].clip(lower_bound, upper_bound)
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, 
                          method: str = 'minmax') -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """특징 정규화"""
        scaler_params = {}
        
        if method == 'minmax':
            # Min-Max 정규화
            for col in df.select_dtypes(include=[np.number]).columns:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val != min_val:
                    df[col] = (df[col] - min_val) / (max_val - min_val)
                scaler_params[col] = {'min': min_val, 'max': max_val}
                
        elif method == 'standard':
            # 표준화
            for col in df.select_dtypes(include=[np.number]).columns:
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val != 0:
                    df[col] = (df[col] - mean_val) / std_val
                scaler_params[col] = {'mean': mean_val, 'std': std_val}
        
        return df, scaler_params
    
    def split_data(self, df: pd.DataFrame, 
                   train_ratio: float = 0.7,
                   val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """데이터 분할"""
        n = len(df)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)
        
        train_df = df.iloc[:train_size]
        val_df = df.iloc[train_size:train_size + val_size]
        test_df = df.iloc[train_size + val_size:]
        
        return train_df, val_df, test_df
    
    def run(self) -> Dict[str, pd.DataFrame]:
        """전체 파이프라인 실행"""
        # 1. 원시 데이터 수집
        df = self.fetch_raw_data()
        
        # 2. 기술적 지표 추가
        df = self.add_technical_indicators(df)
        
        # 3. 특징 생성
        df = self.create_features(df)
        
        # 4. 데이터 정제
        df = self.clean_data()
        
        # 5. 특징 선택 (설정된 특징만)
        if self.config.features:
            available_features = [f for f in self.config.features if f in df.columns]
            df = df[available_features]
        
        # 6. 데이터 분할
        train_df, val_df, test_df = self.split_data(df)
        
        # 7. 정규화
        train_df, scaler_params = self.normalize_features(train_df)
        val_df, _ = self.normalize_features(val_df, method='minmax')
        test_df, _ = self.normalize_features(test_df, method='minmax')
        
        # 결과 저장
        output_dir = Path('data/processed') / self.config.symbol
        output_dir.mkdir(parents=True, exist_ok=True)
        
        train_df.to_csv(output_dir / 'train.csv')
        val_df.to_csv(output_dir / 'val.csv')
        test_df.to_csv(output_dir / 'test.csv')
        
        with open(output_dir / 'scaler_params.json', 'w') as f:
            json.dump(scaler_params, f, indent=2, default=str)
        
        self.logger.info(f"Data pipeline completed. Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return {
            'train': train_df,
            'val': val_df,
            'test': test_df,
            'scaler_params': scaler_params
        }


if __name__ == '__main__':
    # 테스트 실행
    config = DataConfig(
        symbol='AAPL',
        start_date='2020-01-01',
        end_date='2024-01-01',
        interval='1d'
    )
    
    pipeline = DataPipeline(config)
    results = pipeline.run()
    
    print(f"Pipeline completed successfully!")
    print(f"Train shape: {results['train'].shape}")
    print(f"Val shape: {results['val'].shape}")
    print(f"Test shape: {results['test'].shape}")