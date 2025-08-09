#!/usr/bin/env python
"""
MLflow 통합 테스트 스크립트
Phase 3 작업 검증용
"""

import sys
import os
from pathlib import Path

# 프로젝트 루트 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Import 테스트"""
    print("1. Testing imports...")
    errors = []
    
    try:
        from mlops.mlflow.mlflow_tracker import MLflowTracker
        print("   ✓ MLflowTracker import successful")
    except ImportError as e:
        errors.append(f"   ✗ MLflowTracker import failed: {e}")
    
    try:
        from pipelines.data_pipeline import DataPipeline, DataConfig
        print("   ✓ DataPipeline import successful")
    except ImportError as e:
        errors.append(f"   ✗ DataPipeline import failed: {e}")
    
    try:
        from pipelines.training_pipeline import TrainingPipeline, TrainingConfig
        print("   ✓ TrainingPipeline import successful")
    except ImportError as e:
        errors.append(f"   ✗ TrainingPipeline import failed: {e}")
    
    return errors

def test_file_structure():
    """파일 구조 테스트"""
    print("\n2. Testing file structure...")
    required_files = [
        "configs/mlflow_config.yaml",
        "mlops/mlflow/mlflow_tracker.py",
        "pipelines/data_pipeline.py",
        "pipelines/training_pipeline.py",
        "trade_tech/train_mlflow.py",
        "docker-compose.dev.yml",
        "docker-compose.prd.yml",
        "Makefile",
        ".env",
        ".dockerignore"
    ]
    
    errors = []
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"   ✓ {file_path} exists")
        else:
            errors.append(f"   ✗ {file_path} missing")
    
    return errors

def test_docker_config():
    """Docker 설정 테스트"""
    print("\n3. Testing Docker configuration...")
    errors = []
    
    # docker-compose 파일들 유효성 검사
    import subprocess
    compose_files = ["docker-compose.dev.yml", "docker-compose.prd.yml"]
    
    for compose_file in compose_files:
        if Path(compose_file).exists():
            try:
                result = subprocess.run(
                    ["docker-compose", "-f", compose_file, "config", "--quiet"],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    print(f"   ✓ {compose_file} is valid")
                else:
                    errors.append(f"   ✗ {compose_file} validation failed: {result.stderr}")
            except FileNotFoundError:
                print("   ⚠ docker-compose not installed (skipping)")
                break
        else:
            errors.append(f"   ✗ {compose_file} not found")
    
    return errors

def test_config_files():
    """설정 파일 테스트"""
    print("\n4. Testing configuration files...")
    errors = []
    
    import yaml
    
    # MLflow 설정 파일 로드 테스트
    try:
        with open("configs/mlflow_config.yaml", "r") as f:
            config = yaml.safe_load(f)
            if "mlflow" in config:
                print("   ✓ MLflow config is valid")
            else:
                errors.append("   ✗ MLflow config missing 'mlflow' section")
    except Exception as e:
        errors.append(f"   ✗ MLflow config load failed: {e}")
    
    # .env 파일 체크
    try:
        with open(".env", "r") as f:
            env_content = f.read()
            required_vars = ["POSTGRES_USER", "POSTGRES_PASSWORD", "MLFLOW_TRACKING_URI"]
            for var in required_vars:
                if var in env_content:
                    print(f"   ✓ {var} defined in .env")
                else:
                    errors.append(f"   ✗ {var} missing in .env")
    except Exception as e:
        errors.append(f"   ✗ .env file error: {e}")
    
    return errors

def main():
    """메인 테스트 실행"""
    print("=" * 60)
    print("MLflow Integration Test - Phase 3 Validation")
    print("=" * 60)
    
    all_errors = []
    
    # 각 테스트 실행
    all_errors.extend(test_imports())
    all_errors.extend(test_file_structure())
    all_errors.extend(test_docker_config())
    all_errors.extend(test_config_files())
    
    # 결과 요약
    print("\n" + "=" * 60)
    if all_errors:
        print(f"❌ FAILED: {len(all_errors)} errors found")
        print("\nErrors:")
        for error in all_errors:
            print(error)
        return 1
    else:
        print("✅ SUCCESS: All tests passed!")
        print("\nYou can now:")
        print("1. Start services: make up")
        print("2. View MLflow UI: http://localhost:5000")
        print("3. Run training: python trade_tech/train_mlflow.py")
        return 0

if __name__ == "__main__":
    exit(main())