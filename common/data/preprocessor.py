from typing import Dict, Any, Optional, List, Union, Tuple, Callable
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import logging


class DataPreprocessor:
    """데이터 전처리를 위한 범용 클래스"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """내부 헬퍼 메서드"""
        self.config = config or {}
        self.scalers = {}
        self.imputers = {}
        self.encoders = {}
        self.feature_stats = {}
        
    def fit_transform(self, data: pd.DataFrame, 
                     target_column: Optional[str] = None) -> pd.DataFrame:
        """데이터에 전처리 적용 (학습용)"""
        # 복사본 생성
        processed_data = data.copy()
        
        # 결측치 처리
        if self.config.get('handle_missing', True):
            processed_data = self._handle_missing_values(processed_data, fit=True)
            
        # 이상치 처리
        if self.config.get('handle_outliers', False):
            processed_data = self._handle_outliers(processed_data)
            
        # 특징 엔지니어링
        if self.config.get('feature_engineering', True):
            processed_data = self._engineer_features(processed_data)
            
        # 스케일링
        if self.config.get('scaling', True):
            processed_data = self._scale_features(processed_data, 
                                                target_column=target_column, 
                                                fit=True)
            
        # 통계 정보 저장
        self._save_statistics(processed_data)
        
        return processed_data
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """학습된 전처리 적용 (추론용)"""
        # 복사본 생성
        processed_data = data.copy()
        
        # 결측치 처리
        if self.config.get('handle_missing', True):
            processed_data = self._handle_missing_values(processed_data, fit=False)
            
        # 특징 엔지니어링
        if self.config.get('feature_engineering', True):
            processed_data = self._engineer_features(processed_data)
            
        # 스케일링
        if self.config.get('scaling', True):
            processed_data = self._scale_features(processed_data, fit=False)
            
        return processed_data
    
    def _handle_missing_values(self, data: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """결측치 처리"""
        strategy = self.config.get('missing_strategy', 'mean')
        
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        categorical_columns = data.select_dtypes(include=['object', 'category']).columns
        
        # 수치형 변수
        if len(numeric_columns) > 0:
            if fit:
                self.imputers['numeric'] = SimpleImputer(strategy=strategy)
                data[numeric_columns] = self.imputers['numeric'].fit_transform(data[numeric_columns])
            else:
                data[numeric_columns] = self.imputers['numeric'].transform(data[numeric_columns])
                
        # 범주형 변수
        if len(categorical_columns) > 0:
            if fit:
                self.imputers['categorical'] = SimpleImputer(strategy='most_frequent')
                data[categorical_columns] = self.imputers['categorical'].fit_transform(data[categorical_columns])
            else:
                data[categorical_columns] = self.imputers['categorical'].transform(data[categorical_columns])
                
        return data
    
    def _handle_outliers(self, data: pd.DataFrame) -> pd.DataFrame:
        """이상치 처리"""
        method = self.config.get('outlier_method', 'iqr')
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        if method == 'iqr':
            for col in numeric_columns:
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 이상치를 경계값으로 대체
                data[col] = data[col].clip(lower=lower_bound, upper=upper_bound)
                
        elif method == 'zscore':
            threshold = self.config.get('zscore_threshold', 3)
            for col in numeric_columns:
                mean = data[col].mean()
                std = data[col].std()
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
                
                data[col] = data[col].clip(lower=lower_bound, upper=upper_bound)
                
        return data
    
    def _engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """특징 엔지니어링"""
        # 시간 관련 특징 (datetime 컬럼이 있는 경우)
        datetime_columns = data.select_dtypes(include=['datetime64']).columns
        for col in datetime_columns:
            if self.config.get('extract_time_features', True):
                data[f'{col}_year'] = data[col].dt.year
                data[f'{col}_month'] = data[col].dt.month
                data[f'{col}_day'] = data[col].dt.day
                data[f'{col}_dayofweek'] = data[col].dt.dayofweek
                data[f'{col}_hour'] = data[col].dt.hour
                
        # 수치형 변수 간 상호작용
        if self.config.get('create_interactions', False):
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            for i, col1 in enumerate(numeric_columns):
                for col2 in numeric_columns[i+1:]:
                    data[f'{col1}_x_{col2}'] = data[col1] * data[col2]
                    
        # 다항 특징
        if self.config.get('polynomial_features', False):
            degree = self.config.get('polynomial_degree', 2)
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                for d in range(2, degree + 1):
                    data[f'{col}^{d}'] = data[col] ** d
                    
        return data
    
    def _scale_features(self, data: pd.DataFrame, 
                       target_column: Optional[str] = None,
                       fit: bool = True) -> pd.DataFrame:
        """특징 스케일링"""
        scaler_type = self.config.get('scaler_type', 'standard')
        
        # 스케일링할 컬럼 선택
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        if target_column and target_column in numeric_columns:
            numeric_columns.remove(target_column)
            
        if len(numeric_columns) == 0:
            return data
            
        # 스케일러 생성
        if fit:
            if scaler_type == 'standard':
                self.scalers['main'] = StandardScaler()
            elif scaler_type == 'minmax':
                self.scalers['main'] = MinMaxScaler()
            elif scaler_type == 'robust':
                self.scalers['main'] = RobustScaler()
            else:
                raise ValueError(f"Unknown scaler type: {scaler_type}")
                
            data[numeric_columns] = self.scalers['main'].fit_transform(data[numeric_columns])
        else:
            data[numeric_columns] = self.scalers['main'].transform(data[numeric_columns])
            
        return data
    
    def _save_statistics(self, data: pd.DataFrame):
        """데이터 통계 정보 저장"""
        self.feature_stats = {
            'shape': data.shape,
            'dtypes': data.dtypes.to_dict(),
            'missing_values': data.isnull().sum().to_dict(),
            'numeric_stats': data.describe().to_dict()
        }
        
    def inverse_transform(self, data: pd.DataFrame, 
                         columns: Optional[List[str]] = None) -> pd.DataFrame:
        """스케일링 역변환"""
        if 'main' not in self.scalers:
            logging.warning("No scaler found for inverse transform")
            return data
            
        result = data.copy()
        
        if columns is None:
            # 모든 수치형 컬럼
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
            
        if len(columns) > 0:
            result[columns] = self.scalers['main'].inverse_transform(data[columns])
            
        return result


class TimeSeriesPreprocessor(DataPreprocessor):
    """시계열 데이터 전용 전처리기"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """내부 헬퍼 메서드"""
        super().__init__(config)
        self.sequence_length = config.get('sequence_length', 60)
        self.prediction_length = config.get('prediction_length', 1)
        
    def create_sequences(self, data: pd.DataFrame, 
                        target_column: str,
                        feature_columns: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """시계열 시퀀스 생성"""
        if feature_columns is None:
            feature_columns = data.columns.tolist()
            
        # 특징과 타겟 분리
        features = data[feature_columns].values
        targets = data[target_column].values
        
        # 시퀀스 생성
        X, y = [], []
        for i in range(len(features) - self.sequence_length - self.prediction_length + 1):
            X.append(features[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length:i + self.sequence_length + self.prediction_length])
            
        return np.array(X), np.array(y)
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """기술적 지표 추가"""
        result = data.copy()
        
        # 이동평균
        for window in [5, 10, 20, 50]:
            if len(data) >= window:
                result[f'MA_{window}'] = data['Close'].rolling(window=window).mean()
                
        # RSI
        if len(data) >= 14:
            result['RSI'] = self._calculate_rsi(data['Close'])
            
        # MACD
        if len(data) >= 26:
            result['MACD'], result['MACD_signal'] = self._calculate_macd(data['Close'])
            
        # 볼린저 밴드
        if len(data) >= 20:
            result['BB_upper'], result['BB_lower'] = self._calculate_bollinger_bands(data['Close'])
            
        return result
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """RSI 계산"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """MACD 계산"""
        exp1 = prices.ewm(span=12, adjust=False).mean()
        exp2 = prices.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd, signal
    
    def _calculate_bollinger_bands(self, prices: pd.Series, 
                                  window: int = 20, 
                                  num_std: float = 2) -> Tuple[pd.Series, pd.Series]:
        """볼린저 밴드 계산"""
        rolling_mean = prices.rolling(window=window).mean()
        rolling_std = prices.rolling(window=window).std()
        upper_band = rolling_mean + (rolling_std * num_std)
        lower_band = rolling_mean - (rolling_std * num_std)
        return upper_band, lower_band