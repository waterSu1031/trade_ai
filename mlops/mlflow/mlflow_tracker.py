"""
MLflow Experiment Tracker Wrapper
"""

import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
from pathlib import Path
import yaml
import os
from typing import Dict, Any, Optional, List, Union
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
import json
import tempfile
import shutil


class MLflowTracker:
    """MLflow 실험 추적 래퍼 클래스"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Args:
            config_path: MLflow 설정 파일 경로
        """
        self.config = self._load_config(config_path)
        self._setup_mlflow()
        self.client = MlflowClient()
        self.run = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """설정 파일 로드"""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            # 기본 설정
            config = {
                'mlflow': {
                    'tracking_uri': os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'),
                    'experiment': {
                        'name': 'Default-Experiment',
                        'tags': {}
                    }
                }
            }
        
        # 환경변수로 오버라이드
        tracking_uri = os.getenv('MLFLOW_TRACKING_URI')
        if tracking_uri:
            config['mlflow']['tracking_uri'] = tracking_uri
            
        return config
    
    def _setup_mlflow(self):
        """MLflow 초기 설정"""
        mlflow.set_tracking_uri(self.config['mlflow']['tracking_uri'])
        
        # 실험 생성 또는 설정
        experiment_name = self.config['mlflow']['experiment']['name']
        experiment = mlflow.get_experiment_by_name(experiment_name)
        
        if experiment is None:
            experiment_id = mlflow.create_experiment(
                name=experiment_name,
                artifact_location=None,
                tags=self.config['mlflow']['experiment'].get('tags', {})
            )
        else:
            experiment_id = experiment.experiment_id
            
        mlflow.set_experiment(experiment_name)
        self.experiment_id = experiment_id
    
    def start_run(self, run_name: Optional[str] = None, 
                  tags: Optional[Dict[str, str]] = None) -> str:
        """MLflow 실행 시작"""
        if self.run is not None:
            self.end_run()
            
        self.run = mlflow.start_run(
            run_name=run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            tags=tags or {}
        )
        return self.run.info.run_id
    
    def end_run(self):
        """MLflow 실행 종료"""
        if self.run:
            mlflow.end_run()
            self.run = None
    
    def log_params(self, params: Dict[str, Any], prefix: str = ""):
        """파라미터 로깅"""
        flat_params = self._flatten_dict(params, prefix)
        for key, value in flat_params.items():
            if value is not None:
                mlflow.log_param(key, value)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """메트릭 로깅"""
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value, step=step)
    
    def log_model(self, model: nn.Module, 
                  artifact_path: str = "model",
                  registered_model_name: Optional[str] = None,
                  signature: Optional[Any] = None,
                  input_example: Optional[Any] = None):
        """PyTorch 모델 로깅"""
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path=artifact_path,
            registered_model_name=registered_model_name,
            signature=signature,
            input_example=input_example
        )
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        """아티팩트 로깅"""
        mlflow.log_artifact(local_path, artifact_path)
    
    def log_artifacts(self, local_dir: str, artifact_path: Optional[str] = None):
        """디렉토리 전체 아티팩트 로깅"""
        mlflow.log_artifacts(local_dir, artifact_path)
    
    def log_dataset(self, data: Union[pd.DataFrame, np.ndarray], 
                   name: str, context: str = "data"):
        """데이터셋 로깅"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            if isinstance(data, pd.DataFrame):
                data.to_csv(f.name, index=False)
            else:
                pd.DataFrame(data).to_csv(f.name, index=False)
            
            self.log_artifact(f.name, f"{context}/{name}.csv")
            os.unlink(f.name)
    
    def log_figure(self, figure, name: str):
        """Matplotlib figure 로깅"""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            figure.savefig(f.name, dpi=100, bbox_inches='tight')
            self.log_artifact(f.name, f"figures/{name}.png")
            os.unlink(f.name)
    
    def log_dict(self, dictionary: Dict[str, Any], filename: str):
        """딕셔너리를 JSON으로 로깅"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(dictionary, f, indent=2, default=str)
            f.flush()
            self.log_artifact(f.name, f"configs/{filename}.json")
            os.unlink(f.name)
    
    def log_code(self, source_dir: str = "."):
        """소스 코드 로깅"""
        # 코드 스냅샷 생성
        with tempfile.TemporaryDirectory() as tmpdir:
            code_dir = Path(tmpdir) / "code"
            code_dir.mkdir()
            
            # 주요 파일만 복사
            for pattern in ["*.py", "*.yaml", "*.yml", "*.json"]:
                for file in Path(source_dir).glob(f"**/{pattern}"):
                    if not any(skip in str(file) for skip in ['.git', '__pycache__', '.venv']):
                        rel_path = file.relative_to(source_dir)
                        target = code_dir / rel_path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file, target)
            
            self.log_artifacts(str(code_dir), "code")
    
    def _flatten_dict(self, d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        """중첩된 딕셔너리를 평평하게 만들기"""
        items = []
        for k, v in d.items():
            new_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    def get_best_run(self, metric: str = "val_loss", 
                     ascending: bool = True) -> Optional[Dict[str, Any]]:
        """최고 성능 실행 가져오기"""
        runs = mlflow.search_runs(
            experiment_ids=[self.experiment_id],
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
            max_results=1
        )
        
        if not runs.empty:
            return runs.iloc[0].to_dict()
        return None
    
    def load_model(self, run_id: str, model_path: str = "model") -> nn.Module:
        """저장된 모델 로드"""
        model_uri = f"runs:/{run_id}/{model_path}"
        return mlflow.pytorch.load_model(model_uri)
    
    def register_model(self, run_id: str, 
                       model_name: str,
                       model_path: str = "model") -> str:
        """모델 레지스트리에 등록"""
        model_uri = f"runs:/{run_id}/{model_path}"
        mv = mlflow.register_model(model_uri, model_name)
        return mv.version
    
    def transition_model_stage(self, model_name: str, 
                               version: str,
                               stage: str):
        """모델 스테이지 전환"""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage
        )
    
    def __enter__(self):
        """Context manager 진입"""
        self.start_run()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager 종료"""
        self.end_run()


# 간편 사용을 위한 전역 인스턴스
_tracker = None

def get_mlflow_tracker(config_path: Optional[str] = None) -> MLflowTracker:
    """MLflow 트래커 싱글톤 인스턴스 가져오기"""
    global _tracker
    if _tracker is None:
        _tracker = MLflowTracker(config_path)
    return _tracker