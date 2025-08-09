from typing import Dict, Any, Optional, Union, List
import yaml
import json
from pathlib import Path
import os
from dataclasses import dataclass, asdict
import logging


class ConfigManager:
    """설정 관리 클래스"""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """내부 헬퍼 메서드"""
        self.config = {}
        if config_path:
            self.load(config_path)
            
    def load(self, config_path: Union[str, Path]):
        """설정 파일 로드"""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
            
        # 파일 확장자에 따라 로드
        if config_path.suffix == '.yaml' or config_path.suffix == '.yml':
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        elif config_path.suffix == '.json':
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
            
        # 환경 변수로 오버라이드
        self._override_with_env()
        
        logging.info(f"Loaded config from {config_path}")
        
    def save(self, config_path: Union[str, Path]):
        """설정 저장"""
        config_path = Path(config_path)
        
        if config_path.suffix == '.yaml' or config_path.suffix == '.yml':
            with open(config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
        elif config_path.suffix == '.json':
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
                
    def get(self, key: str, default: Any = None) -> Any:
        """중첩된 키로 값 가져오기 (점 표기법 지원)"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
                
        return value
        
    def set(self, key: str, value: Any):
        """중첩된 키로 값 설정"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
            
        config[keys[-1]] = value
        
    def update(self, updates: Dict[str, Any]):
        """여러 값 업데이트"""
        for key, value in updates.items():
            self.set(key, value)
            
    def _override_with_env(self):
        """환경 변수로 설정 오버라이드"""
        # TRADE_로 시작하는 환경 변수 찾기
        for env_key, env_value in os.environ.items():
            if env_key.startswith('TRADE_'):
                # 환경 변수 키를 설정 키로 변환
                config_key = env_key[6:].lower().replace('_', '.')
                
                # 타입 변환 시도
                try:
                    # Boolean
                    if env_value.lower() in ['true', 'false']:
                        value = env_value.lower() == 'true'
                    # Number
                    elif '.' in env_value:
                        value = float(env_value)
                    else:
                        value = int(env_value)
                except ValueError:
                    # String으로 유지
                    value = env_value
                    
                self.set(config_key, value)
                logging.info(f"Override config {config_key} with env var {env_key}")
                
    def to_dict(self) -> Dict[str, Any]:
        """설정을 딕셔너리로 반환"""
        return self.config.copy()
        
    def __getitem__(self, key: str) -> Any:
        """딕셔너리 스타일 접근"""
        return self.get(key)
        
    def __setitem__(self, key: str, value: Any):
        """딕셔너리 스타일 설정"""
        self.set(key, value)


@dataclass
class ModelConfig:
    """모델 설정 데이터클래스"""
    model_type: str
    input_dim: int
    hidden_dim: int
    output_dim: int
    num_layers: int = 2
    dropout: float = 0.1
    activation: str = 'relu'
    
    def to_dict(self) -> Dict[str, Any]:
        """to_dict 함수"""
        return asdict(self)
        
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> 'ModelConfig':
        """from_dict 함수"""
        return cls(**config)


@dataclass
class TrainingConfig:
    """학습 설정 데이터클래스"""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    optimizer: str = 'adam'
    scheduler: Optional[str] = None
    early_stopping_patience: int = 10
    checkpoint_interval: int = 10
    device: str = 'auto'
    
    def __post_init__(self):
        """내부 헬퍼 메서드"""
        if self.device == 'auto':
            import torch
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
    def to_dict(self) -> Dict[str, Any]:
        """to_dict 함수"""
        return asdict(self)
        
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> 'TrainingConfig':
        """from_dict 함수"""
        return cls(**config)


@dataclass
class DataConfig:
    """데이터 설정 데이터클래스"""
    data_path: str
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    sequence_length: int = 60
    prediction_length: int = 1
    scaling: bool = True
    scaler_type: str = 'standard'
    cache_enabled: bool = True
    
    def __post_init__(self):
        """내부 헬퍼 메서드"""
        # 비율 검증
        total = self.train_split + self.val_split + self.test_split
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Train/val/test splits must sum to 1.0, got {total}")
            
    def to_dict(self) -> Dict[str, Any]:
        """to_dict 함수"""
        return asdict(self)
        
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> 'DataConfig':
        """from_dict 함수"""
        return cls(**config)


class ConfigValidator:
    """설정 검증 클래스"""
    
    @staticmethod
    def validate_model_config(config: Dict[str, Any]) -> bool:
        """모델 설정 검증"""
        required_fields = ['model_type', 'input_dim', 'hidden_dim', 'output_dim']
        
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required field: {field}")
                
        if config['input_dim'] <= 0:
            raise ValueError("input_dim must be positive")
            
        if config['hidden_dim'] <= 0:
            raise ValueError("hidden_dim must be positive")
            
        if config['output_dim'] <= 0:
            raise ValueError("output_dim must be positive")
            
        return True
        
    @staticmethod
    def validate_training_config(config: Dict[str, Any]) -> bool:
        """학습 설정 검증"""
        if config.get('epochs', 0) <= 0:
            raise ValueError("epochs must be positive")
            
        if config.get('batch_size', 0) <= 0:
            raise ValueError("batch_size must be positive")
            
        if config.get('learning_rate', 0) <= 0:
            raise ValueError("learning_rate must be positive")
            
        valid_optimizers = ['adam', 'sgd', 'adamw', 'rmsprop']
        if config.get('optimizer', '').lower() not in valid_optimizers:
            raise ValueError(f"optimizer must be one of {valid_optimizers}")
            
        return True


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """여러 설정 딕셔너리 병합"""
    merged = {}
    
    for config in configs:
        merged = _deep_merge(merged, config)
        
    return merged
    

def _deep_merge(dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
    """딕셔너리 깊은 병합"""
    result = dict1.copy()
    
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
            
    return result