from typing import Dict, Any, Optional, Type, Callable, List
import inspect
from pathlib import Path
import json
import importlib
import logging


class Registry:
    """객체 레지스트리 (모델, 데이터셋, 전략 등)"""
    
    def __init__(self, name: str):
        """내부 헬퍼 메서드"""
        self.name = name
        self._registry = {}
        self._metadata = {}
        
    def register(self, name: str, obj: Any, metadata: Optional[Dict[str, Any]] = None):
        """객체 등록"""
        if name in self._registry:
            logging.warning(f"Overwriting existing registration: {name}")
            
        self._registry[name] = obj
        
        # 메타데이터 저장
        if metadata:
            self._metadata[name] = metadata
        else:
            # 자동 메타데이터 생성
            self._metadata[name] = self._generate_metadata(obj)
            
        logging.info(f"Registered {name} in {self.name} registry")
        
    def unregister(self, name: str):
        """객체 등록 해제"""
        if name in self._registry:
            del self._registry[name]
            del self._metadata[name]
            logging.info(f"Unregistered {name} from {self.name} registry")
        else:
            logging.warning(f"Cannot unregister {name}: not found in registry")
            
    def get(self, name: str) -> Any:
        """등록된 객체 가져오기"""
        if name not in self._registry:
            raise KeyError(f"{name} not found in {self.name} registry. "
                         f"Available: {list(self._registry.keys())}")
        return self._registry[name]
        
    def exists(self, name: str) -> bool:
        """객체 존재 여부 확인"""
        return name in self._registry
        
    def list(self) -> List[str]:
        """등록된 모든 객체 이름"""
        return list(self._registry.keys())
        
    def get_metadata(self, name: str) -> Dict[str, Any]:
        """객체 메타데이터 가져오기"""
        if name not in self._metadata:
            return {}
        return self._metadata[name]
        
    def _generate_metadata(self, obj: Any) -> Dict[str, Any]:
        """객체에서 메타데이터 자동 생성"""
        metadata = {
            'type': type(obj).__name__,
            'module': type(obj).__module__ if hasattr(obj, '__module__') else None,
        }
        
        # 함수/클래스인 경우 시그니처 추가
        if inspect.isfunction(obj) or inspect.isclass(obj):
            try:
                metadata['signature'] = str(inspect.signature(obj))
                metadata['docstring'] = inspect.getdoc(obj)
            except:
                pass
                
        # 설정 가능한 속성 추가
        if hasattr(obj, 'get_config'):
            try:
                metadata['config'] = obj.get_config()
            except:
                pass
                
        return metadata
        
    def save(self, filepath: Path):
        """레지스트리 저장"""
        data = {
            'name': self.name,
            'registry': {name: str(obj) for name, obj in self._registry.items()},
            'metadata': self._metadata
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
            
    def __contains__(self, name: str) -> bool:
        """in 연산자 지원"""
        return name in self._registry
        
    def __getitem__(self, name: str) -> Any:
        """[] 연산자 지원"""
        return self.get(name)


class ModelRegistry(Registry):
    """모델 전용 레지스트리"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__('models')
        
    def register_model(self, 
                      name: str,
                      model_class: Type,
                      default_config: Optional[Dict[str, Any]] = None,
                      description: Optional[str] = None):
        """모델 클래스 등록"""
        metadata = {
            'default_config': default_config or {},
            'description': description or '',
            'parameters': self._extract_init_params(model_class)
        }
        
        self.register(name, model_class, metadata)
        
    def create_model(self, name: str, config: Optional[Dict[str, Any]] = None) -> Any:
        """등록된 모델 인스턴스 생성"""
        model_class = self.get(name)
        metadata = self.get_metadata(name)
        
        # 기본 설정과 사용자 설정 병합
        final_config = metadata.get('default_config', {}).copy()
        if config:
            final_config.update(config)
            
        return model_class(final_config)
        
    def _extract_init_params(self, cls: Type) -> Dict[str, Any]:
        """클래스의 __init__ 파라미터 추출"""
        try:
            sig = inspect.signature(cls.__init__)
            params = {}
            
            for param_name, param in sig.parameters.items():
                if param_name in ['self', 'args', 'kwargs']:
                    continue
                    
                param_info = {
                    'type': str(param.annotation) if param.annotation != param.empty else 'Any',
                    'default': param.default if param.default != param.empty else None,
                    'required': param.default == param.empty
                }
                params[param_name] = param_info
                
            return params
        except:
            return {}


class StrategyRegistry(Registry):
    """전략 레지스트리"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__('strategies')
        
    def register_strategy(self,
                         name: str,
                         strategy_func: Callable,
                         required_indicators: Optional[List[str]] = None,
                         parameters: Optional[Dict[str, Any]] = None):
        """전략 함수 등록"""
        metadata = {
            'required_indicators': required_indicators or [],
            'parameters': parameters or {},
            'signature': str(inspect.signature(strategy_func))
        }
        
        self.register(name, strategy_func, metadata)
        
    def get_strategy_info(self, name: str) -> Dict[str, Any]:
        """전략 정보 조회"""
        metadata = self.get_metadata(name)
        return {
            'name': name,
            'required_indicators': metadata.get('required_indicators', []),
            'parameters': metadata.get('parameters', {}),
            'description': metadata.get('docstring', '')
        }


class DatasetRegistry(Registry):
    """데이터셋 레지스트리"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__('datasets')
        
    def register_dataset(self,
                        name: str,
                        dataset_class: Type,
                        data_type: str,
                        features: Optional[List[str]] = None):
        """데이터셋 클래스 등록"""
        metadata = {
            'data_type': data_type,  # 'time_series', 'tabular', etc.
            'features': features or [],
            'class_name': dataset_class.__name__
        }
        
        self.register(name, dataset_class, metadata)


class GlobalRegistry:
    """전역 레지스트리 관리"""
    
    _registries = {
        'models': ModelRegistry(),
        'strategies': StrategyRegistry(),
        'datasets': DatasetRegistry()
    }
    
    @classmethod
    def get_registry(cls, registry_type: str) -> Registry:
        """레지스트리 가져오기"""
        if registry_type not in cls._registries:
            raise ValueError(f"Unknown registry type: {registry_type}. "
                           f"Available: {list(cls._registries.keys())}")
        return cls._registries[registry_type]
        
    @classmethod
    def create_registry(cls, name: str, registry_type: str = 'generic') -> Registry:
        """새 레지스트리 생성"""
        if name in cls._registries:
            logging.warning(f"Registry {name} already exists")
            return cls._registries[name]
            
        if registry_type == 'model':
            registry = ModelRegistry()
        elif registry_type == 'strategy':
            registry = StrategyRegistry()
        elif registry_type == 'dataset':
            registry = DatasetRegistry()
        else:
            registry = Registry(name)
            
        cls._registries[name] = registry
        return registry
        
    @classmethod
    def list_registries(cls) -> List[str]:
        """모든 레지스트리 나열"""
        return list(cls._registries.keys())


# 데코레이터 함수들
def register_model(name: str, **metadata):
    """모델 등록 데코레이터"""
    def decorator(cls):
        """decorator 함수"""
        GlobalRegistry.get_registry('models').register_model(name, cls, **metadata)
        return cls
    return decorator
    

def register_strategy(name: str, **metadata):
    """전략 등록 데코레이터"""
    def decorator(func):
        """decorator 함수"""
        GlobalRegistry.get_registry('strategies').register_strategy(name, func, **metadata)
        return func
    return decorator
    

def register_dataset(name: str, **metadata):
    """데이터셋 등록 데코레이터"""
    def decorator(cls):
        """decorator 함수"""
        GlobalRegistry.get_registry('datasets').register_dataset(name, cls, **metadata)
        return cls
    return decorator