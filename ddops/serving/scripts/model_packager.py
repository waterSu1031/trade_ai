#!/usr/bin/env python
"""
MLflow 모델을 TorchServe MAR 파일로 패키징
"""

import argparse
import os
import tempfile
import shutil
import json
import logging
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
import torch
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelPackager:
    """모델 패키징 클래스"""
    
    def __init__(self, mlflow_uri: str = "http://mlflow:5000"):
        """내부 헬퍼 메서드"""
        self.mlflow_uri = mlflow_uri
        mlflow.set_tracking_uri(mlflow_uri)
        self.client = MlflowClient()
    
    def package_model(
        self, 
        model_name: str, 
        version: str = "latest", 
        output_dir: str = "/home/model-server/model-store"
    ) -> str:
        """모델을 TorchServe MAR 파일로 패키징"""
        
        logger.info(f"Packaging model {model_name} version {version}")
        
        try:
            # 1. MLflow에서 모델 정보 가져오기
            if version == "latest":
                model_versions = self.client.get_latest_versions(
                    model_name, stages=["Production"]
                )
                if not model_versions:
                    model_versions = self.client.get_latest_versions(
                        model_name, stages=["Staging"]
                    )
                if not model_versions:
                    raise ValueError(f"No model version found for {model_name}")
                model_version = model_versions[0]
            else:
                model_version = self.client.get_model_version(model_name, version)
            
            # 2. 임시 디렉토리 생성
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                
                # 3. 모델 다운로드
                model_uri = f"models:/{model_name}/{model_version.version}"
                local_model_path = mlflow.pytorch.load_model(model_uri)
                
                # 4. 모델 파일 저장
                model_file = temp_path / "model.pth"
                torch.jit.save(torch.jit.script(local_model_path), model_file)
                
                # 5. 설정 파일 생성
                self._create_config_file(temp_path, model_version)
                
                # 6. 핸들러 복사
                handler_src = Path(__file__).parent.parent / "torchserve" / "model_handler.py"
                handler_dst = temp_path / "handler.py"
                if handler_src.exists():
                    shutil.copy(handler_src, handler_dst)
                else:
                    logger.warning("Handler file not found, using default")
                
                # 7. requirements 파일 생성
                self._create_requirements_file(temp_path)
                
                # 8. MAR 파일 생성
                mar_file = self._create_mar_file(
                    temp_path, model_name, model_version.version, output_dir
                )
                
                logger.info(f"Successfully packaged model to {mar_file}")
                return mar_file
                
        except Exception as e:
            logger.error(f"Failed to package model: {e}")
            raise
    
    def _create_config_file(self, temp_path: Path, model_version):
        """모델 설정 파일 생성"""
        try:
            # MLflow에서 실행 정보 가져오기
            run = self.client.get_run(model_version.run_id)
            params = run.data.params
            
            config = {
                "model_name": model_version.name,
                "version": model_version.version,
                "seq_len": int(params.get("seq_len", 336)),
                "pred_len": int(params.get("pred_len", 96)),
                "batch_size": int(params.get("batch_size", 32)),
                "feature_columns": params.get("feature_columns", "").split(",") if params.get("feature_columns") else [],
                "created_at": model_version.creation_timestamp,
                "mlflow_run_id": model_version.run_id,
            }
            
            config_file = temp_path / "config.json"
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
                
        except Exception as e:
            logger.warning(f"Could not create config file: {e}")
    
    def _create_requirements_file(self, temp_path: Path):
        """requirements.txt 생성"""
        requirements = [
            "torch>=1.13.0",
            "numpy>=1.21.0",
            "pandas>=1.3.0",
            "mlflow>=2.0.0",
            "yfinance>=0.2.0",
            "scikit-learn>=1.0.0",
        ]
        
        req_file = temp_path / "requirements.txt"
        with open(req_file, 'w') as f:
            f.write('\n'.join(requirements))
    
    def _create_mar_file(
        self, 
        temp_path: Path, 
        model_name: str, 
        version: str, 
        output_dir: str
    ) -> str:
        """torch-model-archiver를 사용해 MAR 파일 생성"""
        
        # 출력 디렉토리 생성
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        mar_filename = f"{model_name.lower()}-{version}.mar"
        mar_filepath = output_path / mar_filename
        
        # 기존 파일 제거
        if mar_filepath.exists():
            mar_filepath.unlink()
        
        # torch-model-archiver 명령어
        cmd = [
            "torch-model-archiver",
            "--model-name", model_name.lower(),
            "--version", version,
            "--serialized-file", str(temp_path / "model.pth"),
            "--handler", str(temp_path / "handler.py"),
            "--extra-files", f"{temp_path}/config.json,{temp_path}/requirements.txt",
            "--export-path", str(output_path),
            "--archive-format", "default"
        ]
        
        # 명령어 실행
        import subprocess
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"torch-model-archiver failed: {result.stderr}")
            raise RuntimeError(f"Failed to create MAR file: {result.stderr}")
        
        logger.info(f"Created MAR file: {mar_filepath}")
        return str(mar_filepath)
    
    def deploy_to_torchserve(
        self, 
        mar_file: str, 
        torchserve_url: str = "http://torchserve:8081"
    ) -> dict:
        """TorchServe에 모델 배포"""
        import requests
        
        try:
            # 1. 기존 모델 언로드 (있다면)
            model_name = Path(mar_file).stem.split('-')[0]
            
            try:
                unload_response = requests.delete(
                    f"{torchserve_url}/models/{model_name}",
                    timeout=30
                )
                logger.info(f"Unloaded existing model: {unload_response.status_code}")
            except:
                logger.info("No existing model to unload")
            
            # 2. 새 모델 등록
            with open(mar_file, 'rb') as f:
                files = {'data': (Path(mar_file).name, f, 'application/x-tar')}
                
                register_response = requests.post(
                    f"{torchserve_url}/models",
                    files=files,
                    data={
                        'initial_workers': '1',
                        'synchronous': 'true'
                    },
                    timeout=60
                )
            
            if register_response.status_code != 200:
                raise RuntimeError(f"Failed to register model: {register_response.text}")
            
            logger.info(f"Successfully deployed model to TorchServe")
            
            return {
                "status": "success",
                "model_name": model_name,
                "mar_file": mar_file,
                "torchserve_response": register_response.json()
            }
            
        except Exception as e:
            logger.error(f"Failed to deploy to TorchServe: {e}")
            raise


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description="Package MLflow model for TorchServe")
    parser.add_argument("--model-name", required=True, help="MLflow model name")
    parser.add_argument("--version", default="latest", help="Model version")
    parser.add_argument("--output-dir", default="/home/model-server/model-store", help="Output directory")
    parser.add_argument("--deploy", action="store_true", help="Deploy to TorchServe after packaging")
    parser.add_argument("--mlflow-uri", default="http://mlflow:5000", help="MLflow tracking URI")
    parser.add_argument("--torchserve-url", default="http://torchserve:8081", help="TorchServe management URL")
    
    args = parser.parse_args()
    
    try:
        # 모델 패키징
        packager = ModelPackager(args.mlflow_uri)
        mar_file = packager.package_model(
            args.model_name, 
            args.version, 
            args.output_dir
        )
        
        print(f"Successfully packaged: {mar_file}")
        
        # TorchServe 배포
        if args.deploy:
            result = packager.deploy_to_torchserve(mar_file, args.torchserve_url)
            print(f"Deployment result: {result}")
            
    except Exception as e:
        logger.error(f"Script failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())