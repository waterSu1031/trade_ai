#!/usr/bin/env python
"""
Airflow DAG 유효성 검증 스크립트
Phase 4 작업 검증용
"""

import os
import sys
from pathlib import Path
import importlib.util
from typing import List, Dict

def test_dag_files() -> List[str]:
    """DAG 파일들 존재 확인"""
    dag_dir = Path('mlops/airflow/dags')
    required_files = [
        'base_ml_pipeline.py',
        'data_collection_dag.py',
        'training_pipeline_dag.py',
        'hyperparameter_tuning_dag.py'
    ]
    
    errors = []
    for file_name in required_files:
        file_path = dag_dir / file_name
        if file_path.exists():
            print(f"✓ {file_name} exists")
        else:
            errors.append(f"✗ {file_name} missing")
    
    return errors

def test_dag_syntax() -> List[str]:
    """DAG 파일들 문법 검사"""
    dag_dir = Path('mlops/airflow/dags')
    errors = []
    
    for py_file in dag_dir.glob('*.py'):
        try:
            spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
            if spec is None:
                errors.append(f"✗ Cannot create spec for {py_file.name}")
                continue
            
            # 문법만 체크 (실제 import는 하지 않음)
            with open(py_file, 'r') as f:
                compile(f.read(), py_file.name, 'exec')
            
            print(f"✓ {py_file.name} syntax OK")
            
        except SyntaxError as e:
            errors.append(f"✗ Syntax error in {py_file.name}: {e}")
        except Exception as e:
            errors.append(f"✗ Error in {py_file.name}: {e}")
    
    return errors

def test_dag_structure() -> List[str]:
    """DAG 구조 검증"""
    errors = []
    dag_dir = Path('mlops/airflow/dags')
    
    # 각 DAG 파일의 필수 요소 확인
    required_elements = {
        'base_ml_pipeline.py': ['BaseMLPipeline', 'check_data_freshness'],
        'data_collection_dag.py': ['fetch_symbol_data', 'process_symbol_data', 'DataCollectionPipeline'],
        'training_pipeline_dag.py': ['train_model_for_symbol', 'evaluate_models', 'TrainingPipeline'],
        'hyperparameter_tuning_dag.py': ['generate_param_grid', 'run_single_experiment', 'HyperparameterTuningPipeline']
    }
    
    for file_name, elements in required_elements.items():
        file_path = dag_dir / file_name
        if not file_path.exists():
            continue
        
        try:
            with open(file_path, 'r') as f:
                content = f.read()
            
            for element in elements:
                if element in content:
                    print(f"✓ {file_name}: {element} found")
                else:
                    errors.append(f"✗ {file_name}: {element} missing")
                    
        except Exception as e:
            errors.append(f"✗ Error reading {file_name}: {e}")
    
    return errors

def test_config_files() -> List[str]:
    """설정 파일들 확인"""
    errors = []
    config_files = [
        'mlops/airflow/variables.json',
        'mlops/airflow/setup_airflow.py',
        'mlops/airflow/airflow.cfg'
    ]
    
    for config_file in config_files:
        if Path(config_file).exists():
            print(f"✓ {config_file} exists")
            
            # JSON 파일 유효성 검사
            if config_file.endswith('.json'):
                try:
                    import json
                    with open(config_file, 'r') as f:
                        json.load(f)
                    print(f"✓ {config_file} is valid JSON")
                except json.JSONDecodeError as e:
                    errors.append(f"✗ {config_file} invalid JSON: {e}")
        else:
            errors.append(f"✗ {config_file} missing")
    
    return errors

def test_docker_integration() -> List[str]:
    """Docker 통합 확인"""
    errors = []
    
    # docker-compose.yml에서 Airflow 서비스 확인
    compose_file = Path('docker-compose.yml')
    if compose_file.exists():
        with open(compose_file, 'r') as f:
            content = f.read()
        
        required_services = ['airflow-webserver', 'airflow-scheduler', 'airflow-init']
        for service in required_services:
            if service in content:
                print(f"✓ Docker service {service} defined")
            else:
                errors.append(f"✗ Docker service {service} missing")
    else:
        errors.append("✗ docker-compose.yml not found")
    
    return errors

def test_dag_variables() -> List[str]:
    """DAG에서 사용하는 변수들 확인"""
    errors = []
    
    # variables.json에서 필수 변수들 확인
    variables_file = Path('mlops/airflow/variables.json')
    if variables_file.exists():
        import json
        with open(variables_file, 'r') as f:
            variables = json.load(f)
        
        required_vars = [
            'mlflow_tracking_uri',
            'trading_symbols',
            'model_type',
            'epochs',
            'learning_rate'
        ]
        
        for var in required_vars:
            if var in variables:
                print(f"✓ Variable {var} defined")
            else:
                errors.append(f"✗ Variable {var} missing")
    else:
        errors.append("✗ variables.json not found")
    
    return errors

def main():
    """메인 테스트 실행"""
    print("=" * 60)
    print("Airflow DAGs Validation - Phase 4 Verification")
    print("=" * 60)
    
    all_errors = []
    
    # 각 테스트 실행
    print("\n1. Testing DAG files existence...")
    all_errors.extend(test_dag_files())
    
    print("\n2. Testing DAG syntax...")
    all_errors.extend(test_dag_syntax())
    
    print("\n3. Testing DAG structure...")
    all_errors.extend(test_dag_structure())
    
    print("\n4. Testing configuration files...")
    all_errors.extend(test_config_files())
    
    print("\n5. Testing Docker integration...")
    all_errors.extend(test_docker_integration())
    
    print("\n6. Testing DAG variables...")
    all_errors.extend(test_dag_variables())
    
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
        print("\nReady to deploy:")
        print("1. Start Airflow: docker-compose up -d airflow-webserver airflow-scheduler")
        print("2. Access UI: http://localhost:8080 (admin/admin)")
        print("3. Setup variables: python mlops/airflow/setup_airflow.py")
        print("4. Enable DAGs in the UI")
        return 0

if __name__ == "__main__":
    exit(main())