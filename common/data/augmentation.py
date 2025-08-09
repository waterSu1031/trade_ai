from typing import Dict, Any, Optional, List, Union, Tuple, Callable
import numpy as np
import pandas as pd
from scipy import signal
import random


class DataAugmenter:
    """데이터 증강을 위한 기본 클래스"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """내부 헬퍼 메서드"""
        self.config = config or {}
        self.augmentation_prob = self.config.get('augmentation_prob', 0.5)
        self.seed = self.config.get('seed', 42)
        np.random.seed(self.seed)
        random.seed(self.seed)
        
    def augment(self, data: Union[np.ndarray, pd.DataFrame], 
                labels: Optional[np.ndarray] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """데이터 증강 적용"""
        if random.random() > self.augmentation_prob:
            return (data, labels) if labels is not None else data
            
        augmented_data = self._apply_augmentation(data)
        
        if labels is not None:
            return augmented_data, labels
        return augmented_data
    
    def _apply_augmentation(self, data: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
        """실제 증강 적용 (서브클래스에서 구현)"""
        return data


class TimeSeriesAugmenter(DataAugmenter):
    """시계열 데이터 전용 증강"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """내부 헬퍼 메서드"""
        super().__init__(config)
        self.noise_level = self.config.get('noise_level', 0.01)
        self.shift_range = self.config.get('shift_range', 5)
        self.scale_range = self.config.get('scale_range', (0.9, 1.1))
        
    def _apply_augmentation(self, data: np.ndarray) -> np.ndarray:
        """시계열 증강 적용"""
        augmentation_methods = [
            self._add_noise,
            self._time_shift,
            self._magnitude_scaling,
            self._window_slicing,
            self._time_warping
        ]
        
        # 랜덤하게 증강 방법 선택
        method = random.choice(augmentation_methods)
        return method(data)
    
    def _add_noise(self, data: np.ndarray) -> np.ndarray:
        """가우시안 노이즈 추가"""
        noise = np.random.normal(0, self.noise_level, data.shape)
        return data + noise * np.std(data)
    
    def _time_shift(self, data: np.ndarray) -> np.ndarray:
        """시간 이동"""
        shift = random.randint(-self.shift_range, self.shift_range)
        if shift == 0:
            return data
            
        if len(data.shape) == 1:
            return np.roll(data, shift)
        else:
            return np.roll(data, shift, axis=0)
    
    def _magnitude_scaling(self, data: np.ndarray) -> np.ndarray:
        """크기 스케일링"""
        scale = random.uniform(*self.scale_range)
        return data * scale
    
    def _window_slicing(self, data: np.ndarray) -> np.ndarray:
        """윈도우 슬라이싱"""
        if len(data) < 10:
            return data
            
        slice_ratio = random.uniform(0.8, 1.0)
        slice_len = int(len(data) * slice_ratio)
        start_idx = random.randint(0, len(data) - slice_len)
        
        if len(data.shape) == 1:
            sliced = data[start_idx:start_idx + slice_len]
        else:
            sliced = data[start_idx:start_idx + slice_len]
            
        # 원래 길이로 보간
        if len(sliced) < len(data):
            indices = np.linspace(0, len(sliced) - 1, len(data))
            if len(data.shape) == 1:
                return np.interp(indices, np.arange(len(sliced)), sliced)
            else:
                # 다차원 데이터의 경우
                result = np.zeros_like(data)
                for i in range(data.shape[1]):
                    result[:, i] = np.interp(indices, np.arange(len(sliced)), sliced[:, i])
                return result
                
        return sliced
    
    def _time_warping(self, data: np.ndarray) -> np.ndarray:
        """시간 왜곡"""
        if len(data) < 10:
            return data
            
        # 왜곡 정도
        sigma = self.config.get('warp_sigma', 0.2)
        knot = self.config.get('warp_knots', 4)
        
        orig_steps = np.arange(len(data))
        
        # 랜덤 왜곡 포인트 생성
        random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot + 2,))
        warp_steps = np.linspace(0, len(data) - 1, num=knot + 2)
        
        # 부드러운 왜곡 함수 생성
        warper = np.interp(orig_steps, warp_steps, random_warps)
        warper = warper * len(data) / warper.sum()
        
        # 누적합으로 새로운 시간 인덱스 생성
        warped_steps = np.cumsum(warper)
        warped_steps = warped_steps * (len(data) - 1) / warped_steps[-1]
        
        # 보간
        if len(data.shape) == 1:
            return np.interp(orig_steps, warped_steps, data)
        else:
            result = np.zeros_like(data)
            for i in range(data.shape[1]):
                result[:, i] = np.interp(orig_steps, warped_steps, data[:, i])
            return result


class TabularAugmenter(DataAugmenter):
    """테이블 데이터 전용 증강"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """내부 헬퍼 메서드"""
        super().__init__(config)
        self.mixup_alpha = self.config.get('mixup_alpha', 0.2)
        self.cutmix_prob = self.config.get('cutmix_prob', 0.5)
        
    def mixup(self, data1: np.ndarray, data2: np.ndarray, 
              label1: Optional[np.ndarray] = None, 
              label2: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Mixup 증강"""
        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        
        mixed_data = lam * data1 + (1 - lam) * data2
        
        if label1 is not None and label2 is not None:
            mixed_label = lam * label1 + (1 - lam) * label2
            return mixed_data, mixed_label
            
        return mixed_data, None
    
    def cutmix(self, data1: np.ndarray, data2: np.ndarray,
               label1: Optional[np.ndarray] = None,
               label2: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """CutMix 증강"""
        n_features = data1.shape[-1]
        
        # 랜덤하게 특징 선택
        n_cut = int(n_features * random.uniform(0.1, 0.5))
        cut_features = random.sample(range(n_features), n_cut)
        
        # 데이터 혼합
        mixed_data = data1.copy()
        mixed_data[..., cut_features] = data2[..., cut_features]
        
        if label1 is not None and label2 is not None:
            # 라벨도 비율에 맞게 혼합
            lam = 1 - (n_cut / n_features)
            mixed_label = lam * label1 + (1 - lam) * label2
            return mixed_data, mixed_label
            
        return mixed_data, None
    
    def feature_noise(self, data: pd.DataFrame) -> pd.DataFrame:
        """특징별 노이즈 추가"""
        noisy_data = data.copy()
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if random.random() < self.config.get('feature_noise_prob', 0.3):
                noise_level = self.config.get('feature_noise_level', 0.05)
                std = data[col].std()
                noise = np.random.normal(0, noise_level * std, len(data))
                noisy_data[col] = data[col] + noise
                
        return noisy_data
    
    def swap_noise(self, data: pd.DataFrame) -> pd.DataFrame:
        """값 교환 노이즈"""
        swapped_data = data.copy()
        n_swaps = int(len(data) * self.config.get('swap_ratio', 0.1))
        
        for _ in range(n_swaps):
            idx1, idx2 = random.sample(range(len(data)), 2)
            col = random.choice(data.columns)
            swapped_data.loc[idx1, col], swapped_data.loc[idx2, col] = \
                swapped_data.loc[idx2, col], swapped_data.loc[idx1, col]
                
        return swapped_data


class AugmentationPipeline:
    """여러 증강 기법을 순차적으로 적용하는 파이프라인"""
    
    def __init__(self, augmenters: List[DataAugmenter]):
        """내부 헬퍼 메서드"""
        self.augmenters = augmenters
        
    def apply(self, data: Union[np.ndarray, pd.DataFrame], 
              labels: Optional[np.ndarray] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """파이프라인 적용"""
        augmented_data = data
        augmented_labels = labels
        
        for augmenter in self.augmenters:
            if augmented_labels is not None:
                augmented_data, augmented_labels = augmenter.augment(augmented_data, augmented_labels)
            else:
                augmented_data = augmenter.augment(augmented_data)
                
        if labels is not None:
            return augmented_data, augmented_labels
        return augmented_data