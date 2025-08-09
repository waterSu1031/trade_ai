"""
Model Loader for FastAPI Serving
MLflow와 통합하여 모델을 동적으로 로드하고 관리
"""

import os
import torch
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import logging
from typing import Dict, Optional, List, Any
from datetime import datetime
import json
import pickle
from pathlib import Path
import hashlib
import asyncio
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class ModelCache:
    """모델 캐시 관리"""
    
    def __init__(self, cache_dir: str = "/tmp/model_cache"):
        """내부 헬퍼 메서드"""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def get_cache_path(self, model_name: str, version: str) -> Path:
        """캐시 경로 생성"""
        cache_key = hashlib.md5(f"{model_name}_{version}".encode()).hexdigest()
        return self.cache_dir / cache_key
    
    def exists(self, model_name: str, version: str) -> bool:
        """캐시 존재 확인"""
        cache_path = self.get_cache_path(model_name, version)
        return cache_path.exists()
    
    def save(self, model_name: str, version: str, model_data: Dict[str, Any]):
        """모델 캐시 저장"""
        cache_path = self.get_cache_path(model_name, version)
        cache_path.mkdir(parents=True, exist_ok=True)
        
        # 모델 저장
        torch.save(model_data['model'], cache_path / "model.pth")
        
        # 메타데이터 저장
        with open(cache_path / "metadata.json", "w") as f:
            json.dump(model_data['metadata'], f)
        
        # 스케일러 저장 (있는 경우)
        if 'scaler' in model_data:
            with open(cache_path / "scaler.pkl", "wb") as f:
                pickle.dump(model_data['scaler'], f)
    
    def load(self, model_name: str, version: str) -> Optional[Dict[str, Any]]:
        """캐시된 모델 로드"""
        cache_path = self.get_cache_path(model_name, version)
        if not cache_path.exists():
            return None
        
        model_data = {}
        
        # 모델 로드
        model_data['model'] = torch.load(
            cache_path / "model.pth",
            map_location='cpu'
        )
        
        # 메타데이터 로드
        with open(cache_path / "metadata.json", "r") as f:
            model_data['metadata'] = json.load(f)
        
        # 스케일러 로드 (있는 경우)
        scaler_path = cache_path / "scaler.pkl"
        if scaler_path.exists():
            with open(scaler_path, "rb") as f:
                model_data['scaler'] = pickle.load(f)
        
        return model_data


class ModelManager:
    """모델 관리자"""
    
    def __init__(self, mlflow_uri: str, cache_dir: str = "/tmp/model_cache"):
        """내부 헬퍼 메서드"""
        self.mlflow_uri = mlflow_uri
        mlflow.set_tracking_uri(mlflow_uri)
        self.client = MlflowClient()
        self.cache = ModelCache(cache_dir)
        self.loaded_models: Dict[str, Dict[str, Any]] = {}
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def check_mlflow_connection(self) -> bool:
        """MLflow 연결 확인"""
        try:
            self.client.search_experiments(max_results=1)
            return True
        except Exception:
            return False
    
    async def list_available_models(self) -> List[Dict[str, Any]]:
        """MLflow에서 사용 가능한 모델 목록"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self._list_models_sync)
    
    def _list_models_sync(self) -> List[Dict[str, Any]]:
        """동기 모델 목록 조회"""
        models = []
        
        try:
            # PatchTST 관련 모델 검색
            for rm in self.client.search_registered_models():
                if 'PatchTST' in rm.name or 'patch' in rm.name.lower():
                    # 각 스테이지별 최신 버전 가져오기
                    for stage in ["Production", "Staging", "None"]:
                        versions = self.client.get_latest_versions(rm.name, stages=[stage])
                        for version in versions:
                            models.append({
                                "name": rm.name,
                                "version": version.version,
                                "stage": version.current_stage,
                                "created_at": version.creation_timestamp,
                                "run_id": version.run_id,
                                "status": version.status,
                                "model_id": f"{rm.name}_v{version.version}"
                            })
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
        
        # 현재 로드된 모델도 포함
        for model_id, model_data in self.loaded_models.items():
            if not any(m['model_id'] == model_id for m in models):
                models.append({
                    "name": model_data['metadata'].get('name', 'Unknown'),
                    "version": model_data['metadata'].get('version', 'Unknown'),
                    "stage": "Loaded",
                    "created_at": model_data['metadata'].get('loaded_at'),
                    "model_id": model_id,
                    "in_memory": True
                })
        
        return models
    
    async def load_model(
        self, 
        model_name: str, 
        version: Optional[str] = "latest",
        stage: Optional[str] = None
    ) -> str:
        """모델 로드"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor, 
            self._load_model_sync, 
            model_name, 
            version, 
            stage
        )
    
    def _load_model_sync(
        self, 
        model_name: str, 
        version: Optional[str] = "latest",
        stage: Optional[str] = None
    ) -> str:
        """동기 모델 로드"""
        try:
            # 모델 ID 생성
            if stage:
                model_id = f"{model_name}_{stage}"
            else:
                model_id = f"{model_name}_v{version}"
            
            # 이미 로드된 경우
            if model_id in self.loaded_models:
                logger.info(f"Model {model_id} already loaded")
                return model_id
            
            # 캐시 확인
            cached_model = self.cache.load(model_name, version)
            if cached_model:
                logger.info(f"Loading model {model_id} from cache")
                self.loaded_models[model_id] = cached_model
                return model_id
            
            # MLflow에서 로드
            logger.info(f"Loading model {model_id} from MLflow")
            
            if stage:
                # 스테이지별 로드
                versions = self.client.get_latest_versions(model_name, stages=[stage])
                if not versions:
                    raise ValueError(f"No model found for {model_name} in stage {stage}")
                model_version = versions[0]
            elif version == "latest":
                # 최신 버전 로드
                versions = self.client.get_latest_versions(model_name, stages=["Production"])
                if not versions:
                    versions = self.client.get_latest_versions(model_name, stages=["Staging"])
                if not versions:
                    versions = self.client.get_latest_versions(model_name, stages=["None"])
                if not versions:
                    raise ValueError(f"No model versions found for {model_name}")
                model_version = versions[0]
            else:
                # 특정 버전 로드
                model_version = self.client.get_model_version(model_name, version)
            
            # 모델 URI
            model_uri = f"models:/{model_name}/{model_version.version}"
            
            # PyTorch 모델 로드
            model = mlflow.pytorch.load_model(model_uri, map_location=self.device)
            model.eval()
            
            # 실행 정보 가져오기
            run = self.client.get_run(model_version.run_id)
            
            # 모델 데이터 구성
            model_data = {
                'model': model,
                'metadata': {
                    'name': model_name,
                    'version': model_version.version,
                    'stage': model_version.current_stage,
                    'run_id': model_version.run_id,
                    'loaded_at': datetime.now().isoformat(),
                    'params': run.data.params,
                    'metrics': run.data.metrics,
                    'seq_len': int(run.data.params.get('seq_len', 336)),
                    'pred_len': int(run.data.params.get('pred_len', 96)),
                    'n_features': int(run.data.params.get('n_features', 7))
                }
            }
            
            # 아티팩트에서 스케일러 로드 시도
            try:
                artifact_path = self.client.download_artifacts(
                    model_version.run_id, 
                    "scaler.pkl"
                )
                with open(artifact_path, "rb") as f:
                    model_data['scaler'] = pickle.load(f)
                logger.info(f"Scaler loaded for model {model_id}")
            except Exception:
                logger.warning(f"No scaler found for model {model_id}")
            
            # 캐시 저장
            self.cache.save(model_name, model_version.version, model_data)
            
            # 메모리에 저장
            self.loaded_models[model_id] = model_data
            
            logger.info(f"Model {model_id} loaded successfully")
            return model_id
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    async def load_default_models(self):
        """기본 모델 로드"""
        default_models = [
            ("PatchTST", "latest", None),
            ("PatchTST_Production", "latest", "Production"),
            ("PatchTST_Tech", "latest", None),
        ]
        
        for model_name, version, stage in default_models:
            try:
                await self.load_model(model_name, version, stage)
            except Exception as e:
                logger.warning(f"Could not load default model {model_name}: {e}")
    
    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """로드된 모델 가져오기"""
        return self.loaded_models.get(model_id)
    
    def get_best_model_for_symbol(self, symbol: str) -> Optional[str]:
        """심볼에 최적화된 모델 선택"""
        # 심볼별 모델 매핑 (예시)
        tech_stocks = ['AAPL', 'GOOGL', 'MSFT', 'META', 'NVDA']
        energy_stocks = ['XOM', 'CVX', 'COP', 'SLB']
        
        if symbol in tech_stocks:
            # 기술주 전용 모델 확인
            for model_id in self.loaded_models:
                if 'Tech' in model_id or 'tech' in model_id.lower():
                    return model_id
        elif symbol in energy_stocks:
            # 에너지 섹터 모델 확인
            for model_id in self.loaded_models:
                if 'Energy' in model_id or 'energy' in model_id.lower():
                    return model_id
        
        # 기본 Production 모델
        for model_id in self.loaded_models:
            if 'Production' in model_id or 'production' in model_id.lower():
                return model_id
        
        # 아무 모델이나 반환
        if self.loaded_models:
            return list(self.loaded_models.keys())[0]
        
        return None
    
    async def unload_model(self, model_id: str):
        """모델 언로드"""
        if model_id in self.loaded_models:
            del self.loaded_models[model_id]
            logger.info(f"Model {model_id} unloaded")
        else:
            raise ValueError(f"Model {model_id} not found")
    
    async def cleanup(self):
        """리소스 정리"""
        self.executor.shutdown(wait=True)
        self.loaded_models.clear()
        logger.info("Model manager cleaned up")