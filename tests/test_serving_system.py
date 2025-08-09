#!/usr/bin/env python
"""
모델 서빙 시스템 유효성 검증 스크립트
Phase 5 작업 검증용
"""

import os
import sys
import json
import requests
from pathlib import Path
from typing import List, Dict, Any

def test_serving_files() -> List[str]:
    """서빙 관련 파일들 존재 확인"""
    errors = []
    
    required_files = {
        'TorchServe Handler': 'mlops/serving/torchserve/model_handler.py',
        'TorchServe Config': 'mlops/serving/config/torchserve_config.properties',
        'FastAPI Gateway': 'mlops/serving/api/serving_gateway.py',
        'Model Packager': 'mlops/serving/scripts/model_packager.py',
        'TorchServe Dockerfile': 'mlops/serving/docker/Dockerfile.torchserve',
        'Gateway Dockerfile': 'mlops/serving/docker/Dockerfile.gateway',
        'Requirements': 'mlops/serving/docker/requirements.txt',
        'Deployment DAG': 'mlops/airflow/dags/model_deployment_dag.py'
    }
    
    for name, filepath in required_files.items():
        file_path = Path(filepath)
        if file_path.exists():
            print(f"✓ {name}: {filepath}")
        else:
            errors.append(f"✗ {name} missing: {filepath}")
    
    return errors

def test_directory_structure() -> List[str]:
    """디렉토리 구조 확인"""
    errors = []
    
    required_dirs = [
        'mlops/serving',
        'mlops/serving/torchserve',
        'mlops/serving/api',
        'mlops/serving/config',
        'mlops/serving/scripts',
        'mlops/serving/docker',
        'mlops/serving/models',
        'mlops/serving/logs'
    ]
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✓ Directory exists: {dir_path}")
        else:
            errors.append(f"✗ Directory missing: {dir_path}")
    
    return errors

def test_docker_integration() -> List[str]:
    """Docker 통합 확인"""
    errors = []
    
    # docker-compose.yml에서 서빙 서비스 확인
    compose_file = Path('docker-compose.yml')
    if compose_file.exists():
        with open(compose_file, 'r') as f:
            content = f.read()
        
        required_services = ['torchserve', 'serving-gateway']
        for service in required_services:
            if service in content:
                print(f"✓ Docker service {service} defined")
            else:
                errors.append(f"✗ Docker service {service} missing")
        
        # 포트 매핑 확인
        port_mappings = ['8080:8080', '8081:8081', '8082:8082', '8000:8000']
        for port in port_mappings:
            if port in content:
                print(f"✓ Port mapping {port} configured")
            else:
                errors.append(f"✗ Port mapping {port} missing")
    else:
        errors.append("✗ docker-compose.yml not found")
    
    return errors

def test_handler_structure() -> List[str]:
    """모델 핸들러 구조 검증"""
    errors = []
    
    handler_file = Path('mlops/serving/torchserve/model_handler.py')
    if not handler_file.exists():
        errors.append("✗ Handler file not found")
        return errors
    
    with open(handler_file, 'r') as f:
        content = f.read()
    
    required_methods = [
        'initialize',
        'preprocess',
        'inference', 
        'postprocess',
        '_load_from_mlflow',
        '_calculate_confidence_intervals'
    ]
    
    for method in required_methods:
        if f"def {method}" in content:
            print(f"✓ Handler method {method} found")
        else:
            errors.append(f"✗ Handler method {method} missing")
    
    return errors

def test_api_gateway_structure() -> List[str]:
    """API 게이트웨이 구조 검증"""
    errors = []
    
    gateway_file = Path('mlops/serving/api/serving_gateway.py')
    if not gateway_file.exists():
        errors.append("✗ Gateway file not found")
        return errors
    
    with open(gateway_file, 'r') as f:
        content = f.read()
    
    required_endpoints = [
        '@app.get("/health"',
        '@app.get("/models"',
        '@app.post("/predict"',
        '@app.post("/predict/batch"',
        '@app.post("/models/{model_name}/deploy"',
        '@app.get("/metrics"'
    ]
    
    for endpoint in required_endpoints:
        if endpoint in content:
            print(f"✓ API endpoint {endpoint} found")
        else:
            errors.append(f"✗ API endpoint {endpoint} missing")
    
    return errors

def test_deployment_dag_structure() -> List[str]:
    """배포 DAG 구조 검증"""
    errors = []
    
    dag_file = Path('mlops/airflow/dags/model_deployment_dag.py')
    if not dag_file.exists():
        errors.append("✗ Deployment DAG file not found")
        return errors
    
    with open(dag_file, 'r') as f:
        content = f.read()
    
    required_functions = [
        'check_model_performance',
        'promote_model_to_staging',
        'run_staging_tests',
        'promote_to_production',
        'update_serving_endpoints',
        'rollback_deployment'
    ]
    
    for func in required_functions:
        if f"def {func}" in content:
            print(f"✓ Deployment function {func} found")
        else:
            errors.append(f"✗ Deployment function {func} missing")
    
    return errors

def test_configuration_files() -> List[str]:
    """설정 파일들 검증"""
    errors = []
    
    # TorchServe 설정
    config_file = Path('mlops/serving/config/torchserve_config.properties')
    if config_file.exists():
        with open(config_file, 'r') as f:
            content = f.read()
        
        required_configs = [
            'inference_address',
            'management_address',
            'model_store',
            'enable_metrics_api',
            'enable_envvars_config'
        ]
        
        for config in required_configs:
            if config in content:
                print(f"✓ TorchServe config {config} found")
            else:
                errors.append(f"✗ TorchServe config {config} missing")
    else:
        errors.append("✗ TorchServe config file not found")
    
    return errors

def test_model_packager() -> List[str]:
    """모델 패키저 검증"""
    errors = []
    
    packager_file = Path('mlops/serving/scripts/model_packager.py')
    if not packager_file.exists():
        errors.append("✗ Model packager not found")
        return errors
    
    with open(packager_file, 'r') as f:
        content = f.read()
    
    required_classes_methods = [
        'class ModelPackager',
        'def package_model',
        'def _create_config_file',
        'def _create_mar_file',
        'def deploy_to_torchserve'
    ]
    
    for item in required_classes_methods:
        if item in content:
            print(f"✓ Packager component {item} found")
        else:
            errors.append(f"✗ Packager component {item} missing")
    
    return errors

def test_dockerfile_validity() -> List[str]:
    """Dockerfile 유효성 검증"""
    errors = []
    
    dockerfiles = {
        'TorchServe': 'mlops/serving/docker/Dockerfile.torchserve',
        'Gateway': 'mlops/serving/docker/Dockerfile.gateway'
    }
    
    for name, dockerfile_path in dockerfiles.items():
        if not Path(dockerfile_path).exists():
            errors.append(f"✗ {name} Dockerfile not found: {dockerfile_path}")
            continue
        
        with open(dockerfile_path, 'r') as f:
            content = f.read()
        
        # 기본 구조 확인
        required_instructions = ['FROM', 'WORKDIR', 'COPY', 'RUN', 'EXPOSE', 'CMD']
        
        for instruction in required_instructions:
            if instruction in content:
                print(f"✓ {name} Dockerfile has {instruction}")
            else:
                errors.append(f"✗ {name} Dockerfile missing {instruction}")
    
    return errors

def test_volume_mappings() -> List[str]:
    """볼륨 매핑 확인"""
    errors = []
    
    expected_volumes = [
        'mlops/serving/models',
        'mlops/serving/logs'
    ]
    
    for vol_path in expected_volumes:
        if Path(vol_path).exists():
            print(f"✓ Volume directory exists: {vol_path}")
        else:
            try:
                Path(vol_path).mkdir(parents=True, exist_ok=True)
                print(f"✓ Created volume directory: {vol_path}")
            except Exception as e:
                errors.append(f"✗ Cannot create volume directory {vol_path}: {e}")
    
    return errors

def main():
    """메인 테스트 실행"""
    print("=" * 60)
    print("Model Serving System Validation - Phase 5 Verification")
    print("=" * 60)
    
    all_errors = []
    
    # 각 테스트 실행
    print("\n1. Testing serving files existence...")
    all_errors.extend(test_serving_files())
    
    print("\n2. Testing directory structure...")
    all_errors.extend(test_directory_structure())
    
    print("\n3. Testing Docker integration...")
    all_errors.extend(test_docker_integration())
    
    print("\n4. Testing handler structure...")
    all_errors.extend(test_handler_structure())
    
    print("\n5. Testing API gateway structure...")
    all_errors.extend(test_api_gateway_structure())
    
    print("\n6. Testing deployment DAG structure...")
    all_errors.extend(test_deployment_dag_structure())
    
    print("\n7. Testing configuration files...")
    all_errors.extend(test_configuration_files())
    
    print("\n8. Testing model packager...")
    all_errors.extend(test_model_packager())
    
    print("\n9. Testing Dockerfile validity...")
    all_errors.extend(test_dockerfile_validity())
    
    print("\n10. Testing volume mappings...")
    all_errors.extend(test_volume_mappings())
    
    # 결과 요약
    print("\n" + "=" * 60)
    if all_errors:
        print(f"❌ VALIDATION FAILED: {len(all_errors)} errors found")
        print("\nErrors:")
        for error in all_errors:
            print(f"  {error}")
        return 1
    else:
        print("✅ VALIDATION SUCCESS: All tests passed!")
        print("\nModel Serving System is ready:")
        print("1. TorchServe: Handles model inference")
        print("2. FastAPI Gateway: Provides REST API")
        print("3. Model Packager: Converts MLflow models to MAR files")
        print("4. Deployment Pipeline: Automates model deployment")
        print("5. Docker Integration: Containerized serving")
        print("\nNext steps:")
        print("1. Build containers: docker-compose build torchserve serving-gateway")
        print("2. Start services: docker-compose up -d torchserve serving-gateway")
        print("3. Test endpoints: curl http://localhost:8000/health")
        return 0

if __name__ == "__main__":
    exit(main())