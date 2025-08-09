import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Union, Tuple
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import warnings
warnings.filterwarnings('ignore')


class FeatureSelector:
    """특징 선택 클래스"""
    
    def __init__(self, method: str = 'mutual_info', k: int = 20):
        """
        Args:
            method: 선택 방법 ('variance', 'correlation', 'mutual_info', 'f_score')
            k: 선택할 특징 수
        """
        self.method = method
        self.k = k
        self.selected_features = None
        self.selector = None
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureSelector':
        """특징 선택 학습"""
        if self.method == 'variance':
            self.selected_features = self._select_by_variance(X)
        elif self.method == 'correlation':
            self.selected_features = self._select_by_correlation(X, y)
        elif self.method == 'mutual_info':
            self.selected_features = self._select_by_mutual_info(X, y)
        elif self.method == 'f_score':
            self.selected_features = self._select_by_f_score(X, y)
        else:
            raise ValueError(f"Unknown method: {self.method}")
            
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """선택된 특징만 반환"""
        if self.selected_features is None:
            raise ValueError("Fit the selector first")
            
        return X[self.selected_features]
        
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """학습 후 변환"""
        return self.fit(X, y).transform(X)
        
    def _select_by_variance(self, X: pd.DataFrame) -> List[str]:
        """분산 기반 선택"""
        variances = X.var()
        # NaN이 아닌 값들만 선택
        variances = variances[~variances.isna()]
        selected = variances.nlargest(self.k).index.tolist()
        return selected
        
    def _select_by_correlation(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """상관관계 기반 선택"""
        if y is None:
            raise ValueError("Target variable required for correlation selection")
            
        correlations = X.corrwith(y).abs()
        correlations = correlations[~correlations.isna()]
        selected = correlations.nlargest(self.k).index.tolist()
        return selected
        
    def _select_by_mutual_info(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """상호 정보량 기반 선택"""
        if y is None:
            raise ValueError("Target variable required for mutual info selection")
            
        # NaN 제거
        mask = ~(X.isna().any(axis=1) | y.isna())
        X_clean = X[mask]
        y_clean = y[mask]
        
        selector = SelectKBest(mutual_info_regression, k=self.k)
        selector.fit(X_clean, y_clean)
        
        # 선택된 특징의 인덱스
        selected_idx = selector.get_support(indices=True)
        selected = X.columns[selected_idx].tolist()
        
        self.selector = selector
        return selected
        
    def _select_by_f_score(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """F-score 기반 선택"""
        if y is None:
            raise ValueError("Target variable required for f-score selection")
            
        # NaN 제거
        mask = ~(X.isna().any(axis=1) | y.isna())
        X_clean = X[mask]
        y_clean = y[mask]
        
        selector = SelectKBest(f_regression, k=self.k)
        selector.fit(X_clean, y_clean)
        
        # 선택된 특징의 인덱스
        selected_idx = selector.get_support(indices=True)
        selected = X.columns[selected_idx].tolist()
        
        self.selector = selector
        return selected


class FeatureTransformer:
    """특징 변환 클래스"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        self.transformations = {}
        
    def add_log_transform(self, columns: List[str], offset: float = 1e-8):
        """로그 변환 추가"""
        self.transformations['log'] = {
            'columns': columns,
            'offset': offset
        }
        
    def add_sqrt_transform(self, columns: List[str]):
        """제곱근 변환 추가"""
        self.transformations['sqrt'] = {
            'columns': columns
        }
        
    def add_reciprocal_transform(self, columns: List[str], offset: float = 1e-8):
        """역수 변환 추가"""
        self.transformations['reciprocal'] = {
            'columns': columns,
            'offset': offset
        }
        
    def add_power_transform(self, columns: List[str], power: float = 2):
        """거듭제곱 변환 추가"""
        self.transformations['power'] = {
            'columns': columns,
            'power': power
        }
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """모든 변환 적용"""
        result = X.copy()
        
        # 로그 변환
        if 'log' in self.transformations:
            config = self.transformations['log']
            for col in config['columns']:
                if col in result.columns:
                    result[f'{col}_log'] = np.log(result[col] + config['offset'])
                    
        # 제곱근 변환
        if 'sqrt' in self.transformations:
            config = self.transformations['sqrt']
            for col in config['columns']:
                if col in result.columns:
                    result[f'{col}_sqrt'] = np.sqrt(np.abs(result[col]))
                    
        # 역수 변환
        if 'reciprocal' in self.transformations:
            config = self.transformations['reciprocal']
            for col in config['columns']:
                if col in result.columns:
                    result[f'{col}_reciprocal'] = 1 / (result[col] + config['offset'])
                    
        # 거듭제곱 변환
        if 'power' in self.transformations:
            config = self.transformations['power']
            for col in config['columns']:
                if col in result.columns:
                    result[f'{col}_power{config["power"]}'] = result[col] ** config['power']
                    
        return result


class DimensionalityReducer:
    """차원 축소 클래스"""
    
    def __init__(self, method: str = 'pca', n_components: int = 10):
        """
        Args:
            method: 축소 방법 ('pca', 'autoencoder')
            n_components: 축소 차원 수
        """
        self.method = method
        self.n_components = n_components
        self.reducer = None
        self.feature_names = None
        
    def fit(self, X: pd.DataFrame) -> 'DimensionalityReducer':
        """차원 축소 학습"""
        # NaN 제거
        X_clean = X.dropna()
        self.feature_names = X.columns.tolist()
        
        if self.method == 'pca':
            self.reducer = PCA(n_components=self.n_components)
            self.reducer.fit(X_clean)
        elif self.method == 'autoencoder':
            # 간단한 autoencoder 구현
            self.reducer = self._build_autoencoder(X_clean.shape[1])
        else:
            raise ValueError(f"Unknown method: {self.method}")
            
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """차원 축소 적용"""
        if self.reducer is None:
            raise ValueError("Fit the reducer first")
            
        X_clean = X.dropna()
        
        if self.method == 'pca':
            reduced = self.reducer.transform(X_clean)
            columns = [f'PC{i+1}' for i in range(reduced.shape[1])]
        else:
            # autoencoder transform
            reduced = self._autoencoder_transform(X_clean)
            columns = [f'AE{i+1}' for i in range(reduced.shape[1])]
            
        return pd.DataFrame(reduced, index=X_clean.index, columns=columns)
        
    def _build_autoencoder(self, input_dim: int):
        """Autoencoder 구축 (간단한 구현)"""
        # 실제 구현은 PyTorch/TensorFlow 사용
        # 여기서는 PCA로 대체
        return PCA(n_components=self.n_components)
        
    def _autoencoder_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Autoencoder 변환"""
        # 실제 구현은 학습된 모델 사용
        # 여기서는 PCA로 대체
        return self.reducer.transform(X)
        
    def get_explained_variance_ratio(self) -> np.ndarray:
        """설명된 분산 비율 (PCA만)"""
        if self.method == 'pca' and hasattr(self.reducer, 'explained_variance_ratio_'):
            return self.reducer.explained_variance_ratio_
        return None


class FeatureInteraction:
    """특징 간 상호작용 생성"""
    
    @staticmethod
    def create_polynomial_features(X: pd.DataFrame, degree: int = 2, 
                                 include_bias: bool = False) -> pd.DataFrame:
        """다항 특징 생성"""
        from sklearn.preprocessing import PolynomialFeatures
        
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        X_poly = poly.fit_transform(X)
        
        # 특징 이름 생성
        feature_names = poly.get_feature_names_out(X.columns)
        
        return pd.DataFrame(X_poly, index=X.index, columns=feature_names)
        
    @staticmethod
    def create_interaction_features(X: pd.DataFrame, 
                                  feature_pairs: Optional[List[Tuple[str, str]]] = None) -> pd.DataFrame:
        """특징 쌍의 상호작용 생성"""
        result = X.copy()
        
        if feature_pairs is None:
            # 모든 쌍 생성 (주의: 많은 특징 생성)
            columns = X.columns
            feature_pairs = [(col1, col2) for i, col1 in enumerate(columns) 
                           for col2 in columns[i+1:]]
            
        for col1, col2 in feature_pairs:
            if col1 in X.columns and col2 in X.columns:
                # 곱셈
                result[f'{col1}_x_{col2}'] = X[col1] * X[col2]
                # 나눗셈 (0 방지)
                result[f'{col1}_div_{col2}'] = X[col1] / (X[col2] + 1e-8)
                
        return result
        
    @staticmethod
    def create_ratio_features(X: pd.DataFrame, 
                            numerators: List[str],
                            denominators: List[str]) -> pd.DataFrame:
        """비율 특징 생성"""
        result = X.copy()
        
        for num in numerators:
            for den in denominators:
                if num != den and num in X.columns and den in X.columns:
                    result[f'{num}_ratio_{den}'] = X[num] / (X[den] + 1e-8)
                    
        return result


class TimeSeriesFeatures:
    """시계열 특화 특징 생성"""
    
    @staticmethod
    def create_lag_features(X: pd.DataFrame, columns: List[str], 
                          lags: List[int]) -> pd.DataFrame:
        """지연 특징 생성"""
        result = X.copy()
        
        for col in columns:
            if col in X.columns:
                for lag in lags:
                    result[f'{col}_lag_{lag}'] = X[col].shift(lag)
                    
        return result
        
    @staticmethod
    def create_rolling_features(X: pd.DataFrame, columns: List[str],
                              windows: List[int],
                              functions: List[str] = ['mean', 'std', 'min', 'max']) -> pd.DataFrame:
        """롤링 윈도우 특징 생성"""
        result = X.copy()
        
        for col in columns:
            if col in X.columns:
                for window in windows:
                    for func in functions:
                        if func == 'mean':
                            result[f'{col}_rolling_{window}_{func}'] = X[col].rolling(window).mean()
                        elif func == 'std':
                            result[f'{col}_rolling_{window}_{func}'] = X[col].rolling(window).std()
                        elif func == 'min':
                            result[f'{col}_rolling_{window}_{func}'] = X[col].rolling(window).min()
                        elif func == 'max':
                            result[f'{col}_rolling_{window}_{func}'] = X[col].rolling(window).max()
                            
        return result
        
    @staticmethod
    def create_diff_features(X: pd.DataFrame, columns: List[str],
                           periods: List[int] = [1]) -> pd.DataFrame:
        """차분 특징 생성"""
        result = X.copy()
        
        for col in columns:
            if col in X.columns:
                for period in periods:
                    result[f'{col}_diff_{period}'] = X[col].diff(period)
                    result[f'{col}_pct_change_{period}'] = X[col].pct_change(period)
                    
        return result