from typing import Dict, Any
from dataclasses import dataclass
from pathlib import Path

from ..common.utils.config import ModelConfig, TrainingConfig, DataConfig


@dataclass
class TechModelConfig(ModelConfig):
    """Tech 모듈 모델 설정"""
    # PatchTST 특화 설정
    patch_len: int = 16
    stride: int = 8
    n_heads: int = 8
    d_ff: int = 256
    norm_eps: float = 1e-5
    revin: bool = True
    
    # 시계열 설정
    seq_len: int = 336  # 입력 시퀀스 길이
    pred_len: int = 96  # 예측 길이
    
    # 기본값 오버라이드
    model_type: str = 'patch_tst'
    activation: str = 'gelu'


@dataclass
class TechDataConfig(DataConfig):
    """Tech 모듈 데이터 설정"""
    # 기술 지표 설정
    use_technical_indicators: bool = True
    indicators: list = None  # None이면 모든 기본 지표 사용
    
    # 데이터 소스
    symbol: str = 'AAPL'
    interval: str = '1d'  # 1m, 5m, 15m, 30m, 60m, 1d, 1wk, 1mo
    start_date: str = None  # None이면 1년 전부터
    end_date: str = None    # None이면 현재까지
    
    # 특징 엔지니어링
    feature_engineering: bool = True
    lag_features: list = None  # [1, 2, 3, 5, 10]
    rolling_windows: list = None  # [5, 10, 20, 50]
    
    # 타겟 설정
    target_column: str = 'Close'
    target_transform: str = 'returns'  # 'price', 'returns', 'log_returns'
    
    def __post_init__(self):
        """내부 헬퍼 메서드"""
        super().__post_init__()
        
        # 기본 지표 설정
        if self.indicators is None:
            self.indicators = [
                'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50',
                'EMA_5', 'EMA_10', 'EMA_20',
                'RSI_14', 'MACD', 'BB', 'ATR_14',
                'STOCH', 'OBV', 'ADX_14'
            ]
            
        # 기본 지연 특징
        if self.lag_features is None:
            self.lag_features = [1, 2, 3, 5, 10]
            
        # 기본 롤링 윈도우
        if self.rolling_windows is None:
            self.rolling_windows = [5, 10, 20, 50]


@dataclass
class TechTrainingConfig(TrainingConfig):
    """Tech 모듈 학습 설정"""
    # 학습 전략
    train_mode: str = 'walk_forward'  # 'standard', 'walk_forward', 'expanding_window'
    
    # Walk-forward 설정
    in_sample_ratio: float = 0.8
    step_size: int = 20  # 재학습 주기
    
    # 검증 설정
    validation_method: str = 'time_series_split'  # 'random', 'time_series_split', 'purged'
    n_splits: int = 5
    
    # 손실 함수
    loss_function: str = 'mse'  # 'mse', 'mae', 'mape', 'smape'
    loss_weights: Dict[str, float] = None  # 다중 손실 가중치
    
    # 평가 메트릭
    metrics: list = None
    
    def __post_init__(self):
        """내부 헬퍼 메서드"""
        super().__post_init__()
        
        # 기본 메트릭 설정
        if self.metrics is None:
            self.metrics = [
                'mse', 'mae', 'rmse', 'mape', 'smape',
                'direction_accuracy', 'sharpe_ratio'
            ]


class TechConfig:
    """Tech 모듈 전체 설정"""
    
    def __init__(self, config_path: Path = None):
        """내부 헬퍼 메서드"""
        if config_path and config_path.exists():
            # 파일에서 로드
            import yaml
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
                
            self.model = TechModelConfig(**config_dict.get('model', {}))
            self.data = TechDataConfig(**config_dict.get('data', {}))
            self.training = TechTrainingConfig(**config_dict.get('training', {}))
        else:
            # 기본값 사용
            self.model = TechModelConfig(
                input_dim=7,  # OHLCV + 지표들
                hidden_dim=128,
                output_dim=1,  # 단일 종목 예측
                num_layers=3
            )
            self.data = TechDataConfig()
            self.training = TechTrainingConfig()
            
    def save(self, config_path: Path):
        """설정 저장"""
        import yaml
        
        config_dict = {
            'model': self.model.to_dict(),
            'data': self.data.to_dict(),
            'training': self.training.to_dict()
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
            
    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        return {
            'model': self.model.to_dict(),
            'data': self.data.to_dict(),
            'training': self.training.to_dict()
        }
        
    def validate(self) -> bool:
        """설정 검증"""
        # 모델 설정 검증
        if self.model.seq_len <= 0:
            raise ValueError("seq_len must be positive")
            
        if self.model.pred_len <= 0:
            raise ValueError("pred_len must be positive")
            
        if self.model.patch_len > self.model.seq_len:
            raise ValueError("patch_len cannot be larger than seq_len")
            
        # 데이터 설정 검증
        if self.data.sequence_length != self.model.seq_len:
            self.data.sequence_length = self.model.seq_len
            
        if self.data.prediction_length != self.model.pred_len:
            self.data.prediction_length = self.model.pred_len
            
        # 학습 설정 검증
        if self.training.train_mode == 'walk_forward':
            if self.training.in_sample_ratio <= 0 or self.training.in_sample_ratio >= 1:
                raise ValueError("in_sample_ratio must be between 0 and 1")
                
        return True


# 기본 설정 프리셋
PRESETS = {
    'quick_test': {
        'model': {
            'seq_len': 60,
            'pred_len': 10,
            'patch_len': 10,
            'hidden_dim': 64,
            'num_layers': 2
        },
        'training': {
            'epochs': 10,
            'batch_size': 64
        }
    },
    'daily_forecast': {
        'model': {
            'seq_len': 252,  # 1년 거래일
            'pred_len': 20,   # 1개월 예측
            'patch_len': 20,
            'hidden_dim': 128,
            'num_layers': 4
        },
        'data': {
            'interval': '1d'
        },
        'training': {
            'epochs': 100,
            'batch_size': 32
        }
    },
    'intraday': {
        'model': {
            'seq_len': 390,  # 1일 분봉 (6.5시간)
            'pred_len': 30,   # 30분 예측
            'patch_len': 30,
            'hidden_dim': 256,
            'num_layers': 4
        },
        'data': {
            'interval': '1m'
        },
        'training': {
            'epochs': 50,
            'batch_size': 64,
            'learning_rate': 5e-4
        }
    }
}


def get_preset_config(preset_name: str) -> TechConfig:
    """프리셋 설정 가져오기"""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {list(PRESETS.keys())}")
        
    config = TechConfig()
    preset = PRESETS[preset_name]
    
    # 프리셋 적용
    for section, values in preset.items():
        section_obj = getattr(config, section)
        for key, value in values.items():
            setattr(section_obj, key, value)
            
    return config