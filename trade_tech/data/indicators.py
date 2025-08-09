import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Union, Tuple
from abc import ABC, abstractmethod
import talib


class TechnicalIndicator(ABC):
    """기술 지표 기본 클래스"""
    
    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """지표 계산"""
        pass
        
    @property
    @abstractmethod
    def name(self) -> str:
        """지표 이름"""
        pass


class MovingAverage(TechnicalIndicator):
    """이동평균"""
    
    def __init__(self, period: int, ma_type: str = 'SMA'):
        """내부 헬퍼 메서드"""
        self.period = period
        self.ma_type = ma_type.upper()
        
    @property
    def name(self) -> str:
        """name 함수"""
        return f"{self.ma_type}_{self.period}"
        
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """이동평균 계산"""
        close = data['Close'].values
        
        if self.ma_type == 'SMA':
            return pd.Series(talib.SMA(close, timeperiod=self.period), 
                           index=data.index, name=self.name)
        elif self.ma_type == 'EMA':
            return pd.Series(talib.EMA(close, timeperiod=self.period), 
                           index=data.index, name=self.name)
        elif self.ma_type == 'WMA':
            return pd.Series(talib.WMA(close, timeperiod=self.period), 
                           index=data.index, name=self.name)
        else:
            raise ValueError(f"Unknown MA type: {self.ma_type}")


class RSI(TechnicalIndicator):
    """Relative Strength Index"""
    
    def __init__(self, period: int = 14):
        """내부 헬퍼 메서드"""
        self.period = period
        
    @property
    def name(self) -> str:
        """name 함수"""
        return f"RSI_{self.period}"
        
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """RSI 계산"""
        close = data['Close'].values
        rsi = talib.RSI(close, timeperiod=self.period)
        return pd.Series(rsi, index=data.index, name=self.name)


class MACD(TechnicalIndicator):
    """Moving Average Convergence Divergence"""
    
    def __init__(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9):
        """내부 헬퍼 메서드"""
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        
    @property
    def name(self) -> str:
        """name 함수"""
        return "MACD"
        
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """MACD 계산 (여러 시리즈 반환)"""
        close = data['Close'].values
        
        macd, signal, hist = talib.MACD(
            close, 
            fastperiod=self.fast_period,
            slowperiod=self.slow_period,
            signalperiod=self.signal_period
        )
        
        return pd.DataFrame({
            'MACD': macd,
            'MACD_signal': signal,
            'MACD_hist': hist
        }, index=data.index)


class BollingerBands(TechnicalIndicator):
    """볼린저 밴드"""
    
    def __init__(self, period: int = 20, num_std: float = 2.0):
        """내부 헬퍼 메서드"""
        self.period = period
        self.num_std = num_std
        
    @property
    def name(self) -> str:
        """name 함수"""
        return "BB"
        
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """볼린저 밴드 계산"""
        close = data['Close'].values
        
        upper, middle, lower = talib.BBANDS(
            close,
            timeperiod=self.period,
            nbdevup=self.num_std,
            nbdevdn=self.num_std,
            matype=0
        )
        
        return pd.DataFrame({
            'BB_upper': upper,
            'BB_middle': middle,
            'BB_lower': lower
        }, index=data.index)


class ATR(TechnicalIndicator):
    """Average True Range"""
    
    def __init__(self, period: int = 14):
        """내부 헬퍼 메서드"""
        self.period = period
        
    @property
    def name(self) -> str:
        """name 함수"""
        return f"ATR_{self.period}"
        
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """ATR 계산"""
        high = data['High'].values
        low = data['Low'].values
        close = data['Close'].values
        
        atr = talib.ATR(high, low, close, timeperiod=self.period)
        return pd.Series(atr, index=data.index, name=self.name)


class Stochastic(TechnicalIndicator):
    """Stochastic Oscillator"""
    
    def __init__(self, fastk_period: int = 14, slowk_period: int = 3, slowd_period: int = 3):
        """내부 헬퍼 메서드"""
        self.fastk_period = fastk_period
        self.slowk_period = slowk_period
        self.slowd_period = slowd_period
        
    @property
    def name(self) -> str:
        """name 함수"""
        return "STOCH"
        
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Stochastic 계산"""
        high = data['High'].values
        low = data['Low'].values
        close = data['Close'].values
        
        slowk, slowd = talib.STOCH(
            high, low, close,
            fastk_period=self.fastk_period,
            slowk_period=self.slowk_period,
            slowd_period=self.slowd_period
        )
        
        return pd.DataFrame({
            'STOCH_K': slowk,
            'STOCH_D': slowd
        }, index=data.index)


class OBV(TechnicalIndicator):
    """On Balance Volume"""
    
    @property
    def name(self) -> str:
        """name 함수"""
        return "OBV"
        
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """OBV 계산"""
        close = data['Close'].values
        volume = data['Volume'].values
        
        obv = talib.OBV(close, volume)
        return pd.Series(obv, index=data.index, name=self.name)


class ADX(TechnicalIndicator):
    """Average Directional Index"""
    
    def __init__(self, period: int = 14):
        """내부 헬퍼 메서드"""
        self.period = period
        
    @property
    def name(self) -> str:
        """name 함수"""
        return f"ADX_{self.period}"
        
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """ADX 계산"""
        high = data['High'].values
        low = data['Low'].values
        close = data['Close'].values
        
        adx = talib.ADX(high, low, close, timeperiod=self.period)
        return pd.Series(adx, index=data.index, name=self.name)


class CustomIndicator(TechnicalIndicator):
    """사용자 정의 지표"""
    
    def __init__(self, name: str, func: callable):
        """내부 헬퍼 메서드"""
        self._name = name
        self.func = func
        
    @property
    def name(self) -> str:
        """name 함수"""
        return self._name
        
    def calculate(self, data: pd.DataFrame) -> Union[pd.Series, pd.DataFrame]:
        """사용자 정의 함수 실행"""
        return self.func(data)


class IndicatorCalculator:
    """여러 기술 지표를 계산하는 클래스"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        self.indicators = {}
        self._setup_default_indicators()
        
    def _setup_default_indicators(self):
        """기본 지표 설정"""
        # 이동평균
        for period in [5, 10, 20, 50, 200]:
            self.add_indicator(MovingAverage(period, 'SMA'))
            
        # RSI
        self.add_indicator(RSI(14))
        
        # MACD
        self.add_indicator(MACD())
        
        # 볼린저 밴드
        self.add_indicator(BollingerBands())
        
        # ATR
        self.add_indicator(ATR())
        
        # Stochastic
        self.add_indicator(Stochastic())
        
        # OBV
        self.add_indicator(OBV())
        
        # ADX
        self.add_indicator(ADX())
        
    def add_indicator(self, indicator: TechnicalIndicator):
        """지표 추가"""
        self.indicators[indicator.name] = indicator
        
    def remove_indicator(self, name: str):
        """지표 제거"""
        if name in self.indicators:
            del self.indicators[name]
            
    def calculate_all(self, data: pd.DataFrame, 
                     indicators: Optional[List[str]] = None) -> pd.DataFrame:
        """모든 지표 계산"""
        result = data.copy()
        
        # 계산할 지표 선택
        if indicators is None:
            indicators_to_calc = self.indicators.values()
        else:
            indicators_to_calc = [self.indicators[name] for name in indicators 
                                 if name in self.indicators]
            
        # 지표 계산
        for indicator in indicators_to_calc:
            try:
                calc_result = indicator.calculate(data)
                
                if isinstance(calc_result, pd.Series):
                    result[calc_result.name] = calc_result
                elif isinstance(calc_result, pd.DataFrame):
                    for col in calc_result.columns:
                        result[col] = calc_result[col]
                        
            except Exception as e:
                print(f"Error calculating {indicator.name}: {e}")
                
        return result
        
    def calculate_single(self, data: pd.DataFrame, indicator_name: str) -> Union[pd.Series, pd.DataFrame]:
        """단일 지표 계산"""
        if indicator_name not in self.indicators:
            raise ValueError(f"Unknown indicator: {indicator_name}")
            
        return self.indicators[indicator_name].calculate(data)


class FeatureEngineering:
    """기술적 특징 엔지니어링"""
    
    @staticmethod
    def price_features(data: pd.DataFrame) -> pd.DataFrame:
        """가격 관련 특징"""
        features = pd.DataFrame(index=data.index)
        
        # 수익률
        features['returns'] = data['Close'].pct_change()
        features['log_returns'] = np.log(data['Close'] / data['Close'].shift(1))
        
        # 가격 비율
        features['high_low_ratio'] = data['High'] / data['Low']
        features['close_open_ratio'] = data['Close'] / data['Open']
        
        # 가격 위치
        features['price_position'] = (data['Close'] - data['Low']) / (data['High'] - data['Low'])
        
        # 변동성
        features['intraday_volatility'] = (data['High'] - data['Low']) / data['Close']
        
        return features
        
    @staticmethod
    def volume_features(data: pd.DataFrame) -> pd.DataFrame:
        """거래량 관련 특징"""
        features = pd.DataFrame(index=data.index)
        
        # 거래량 비율
        features['volume_ratio'] = data['Volume'] / data['Volume'].rolling(20).mean()
        
        # 가격-거래량 관계
        features['price_volume'] = data['Close'] * data['Volume']
        features['vwap'] = features['price_volume'].rolling(20).sum() / data['Volume'].rolling(20).sum()
        
        return features
        
    @staticmethod
    def pattern_features(data: pd.DataFrame) -> pd.DataFrame:
        """패턴 관련 특징"""
        features = pd.DataFrame(index=data.index)
        
        # 캔들 패턴
        features['body_size'] = abs(data['Close'] - data['Open']) / data['Close']
        features['upper_shadow'] = (data['High'] - data[['Close', 'Open']].max(axis=1)) / data['Close']
        features['lower_shadow'] = (data[['Close', 'Open']].min(axis=1) - data['Low']) / data['Close']
        
        # 추세
        features['trend_5'] = data['Close'] / data['Close'].shift(5) - 1
        features['trend_20'] = data['Close'] / data['Close'].shift(20) - 1
        
        return features