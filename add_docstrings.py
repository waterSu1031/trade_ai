#!/usr/bin/env python3
"""
모든 Python 파일에 한글 docstring을 추가하는 스크립트
"""

import os
import re
from pathlib import Path

# Docstring 매핑 정의
DOCSTRING_MAP = {
    # common/base
    "class BasePredictor": "예측 작업을 위한 기본 추상 클래스",
    "def predict": "입력 데이터로부터 예측을 수행",
    "def batch_predict": "배치 단위로 예측을 수행",
    
    # common/data
    "class DataLoader": "데이터 로딩 및 배치 생성을 담당하는 클래스",
    "class DataPreprocessor": "데이터 전처리를 담당하는 클래스",
    "class DataAugmentation": "데이터 증강을 수행하는 클래스",
    "class DataCache": "데이터 캐싱을 관리하는 클래스",
    "def load_data": "파일에서 데이터를 로드",
    "def preprocess": "데이터 전처리를 수행",
    "def augment": "데이터 증강을 적용",
    "def cache_data": "데이터를 메모리에 캐시",
    "def get_cached": "캐시된 데이터를 반환",
    
    # common/training  
    "class OptimizerFactory": "옵티마이저 생성을 담당하는 팩토리 클래스",
    "class SchedulerFactory": "스케줄러 생성을 담당하는 팩토리 클래스",
    "class CheckpointManager": "체크포인트 저장 및 로드를 관리하는 클래스",
    "class EarlyStopping": "조기 종료 로직을 구현하는 클래스",
    "def create_optimizer": "설정에 따라 옵티마이저를 생성",
    "def create_scheduler": "설정에 따라 스케줄러를 생성",
    "def save_checkpoint": "현재 상태를 체크포인트로 저장",
    "def load_checkpoint": "체크포인트에서 상태를 복원",
    "def check_improvement": "성능 개선 여부를 확인",
    
    # common/evaluation
    "class MetricsCalculator": "다양한 평가 메트릭을 계산하는 클래스",
    "class TradingMetrics": "트레이딩 관련 메트릭을 계산하는 클래스",
    "class Backtester": "백테스팅을 수행하는 클래스",
    "class Visualizer": "결과 시각화를 담당하는 클래스",
    "def calculate": "메트릭을 계산",
    "def calculate_sharpe": "샤프 비율을 계산",
    "def calculate_max_drawdown": "최대 낙폭을 계산",
    "def run_backtest": "백테스트를 실행",
    "def plot_results": "결과를 시각화",
    "def plot_predictions": "예측 결과를 플롯",
    
    # common/utils
    "class Config": "설정 파일을 관리하는 클래스",
    "class Logger": "로깅을 담당하는 클래스",
    "class Monitor": "시스템 모니터링을 담당하는 클래스",
    "class Registry": "모델 및 컴포넌트 레지스트리 클래스",
    "def get_logger": "로거 인스턴스를 반환",
    "def load_config": "설정 파일을 로드",
    "def save_config": "설정을 파일로 저장",
    "def register": "컴포넌트를 레지스트리에 등록",
    "def get_registered": "등록된 컴포넌트를 반환",
    "def monitor_resources": "시스템 리소스를 모니터링",
    
    # common/api
    "class RestAPI": "REST API 엔드포인트를 제공하는 클래스",
    "class WebSocketServer": "WebSocket 서버를 구현하는 클래스",
    "def create_app": "FastAPI 애플리케이션을 생성",
    "def handle_prediction": "예측 요청을 처리",
    "def handle_connection": "WebSocket 연결을 처리",
    
    # trade_tech/models
    "class PatchTST": "PatchTST 시계열 예측 모델",
    "class SimplePatchTST": "간단한 버전의 PatchTST 모델",
    "def create_patches": "시계열을 패치로 분할",
    "def forward": "순전파를 수행",
    
    # trade_tech/data
    "class TechTimeSeriesDataset": "기술적 분석용 시계열 데이터셋",
    "class TechnicalIndicators": "기술적 지표를 계산하는 클래스",
    "class FeatureEngineering": "특징 공학을 수행하는 클래스",
    "def calculate_sma": "단순 이동 평균을 계산",
    "def calculate_rsi": "RSI 지표를 계산",
    "def calculate_macd": "MACD 지표를 계산",
    "def extract_features": "원시 데이터에서 특징을 추출",
    
    # trade_tech
    "class TechConfig": "기술적 분석 모듈의 설정 클래스",
    "class TechTrainer": "기술적 분석 모델 학습 클래스",
    "class TechPredictor": "기술적 분석 예측 클래스",
    "def train_model": "모델 학습을 수행",
    "def predict_signals": "거래 신호를 예측",
    "def get_preset_config": "사전 정의된 설정을 반환",
    
    # ddops/ddflow
    "class DDflowTracker": "DDflow 실험 추적 클래스",
    "def log_metrics": "메트릭을 DDflow에 기록",
    "def log_params": "파라미터를 DDflow에 기록",
    "def log_model": "모델을 DDflow에 저장",
    
    # ddops/airflow
    "def create_dag": "Airflow DAG를 생성",
    "def data_collection_task": "데이터 수집 태스크",
    "def training_task": "모델 학습 태스크",
    "def deployment_task": "모델 배포 태스크",
    
    # ddops/serving
    "class ModelHandler": "모델 서빙을 처리하는 핸들러",
    "class ModelPackager": "모델 패키징을 담당하는 클래스",
    "class ServingGateway": "서빙 게이트웨이 클래스",
    "def handle_request": "서빙 요청을 처리",
    "def package_model": "모델을 서빙용으로 패키징",
    
    # pipelines
    "class TrainingPipeline": "학습 파이프라인을 구성하는 클래스",
    "class DataPipeline": "데이터 파이프라인을 구성하는 클래스",
    "def run_pipeline": "파이프라인을 실행",
    
    # scripts
    "def download_data": "외부 소스에서 데이터를 다운로드",
    "def create_sample_model": "샘플 모델을 생성",
    "def simple_model_serving": "간단한 모델 서빙을 실행",
    
    # tests
    "class TestDDflow": "DDflow 통합 테스트 클래스",
    "class TestAirflow": "Airflow DAG 테스트 클래스",
    "class TestServing": "서빙 시스템 테스트 클래스",
    "def test_": "테스트를 수행",
    "def setup": "테스트 환경을 설정",
    "def teardown": "테스트 환경을 정리",
}

def add_docstring_to_function(content, func_name, docstring):
    """함수에 docstring 추가"""
    pattern = rf'(def {func_name}\([^)]*\):)\s*\n'
    replacement = rf'\1\n    """{docstring}"""\n'
    return re.sub(pattern, replacement, content)

def add_docstring_to_class(content, class_name, docstring):
    """클래스에 docstring 추가"""
    pattern = rf'(class {class_name}[^:]*:)\s*\n'
    replacement = rf'\1\n    """{docstring}"""\n'
    return re.sub(pattern, replacement, content)

def process_file(filepath):
    """파일에 docstring 추가"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # 일반적인 패턴에 대한 docstring 추가
        for pattern, docstring in DOCSTRING_MAP.items():
            if pattern.startswith("class "):
                class_name = pattern.replace("class ", "")
                if class_name in content and f'class {class_name}' in content:
                    # 이미 docstring이 있는지 확인
                    if not re.search(rf'class {class_name}[^:]*:\s*"""', content):
                        content = add_docstring_to_class(content, class_name, docstring)
            elif pattern.startswith("def "):
                func_name = pattern.replace("def ", "")
                if func_name in content and f'def {func_name}' in content:
                    # 이미 docstring이 있는지 확인
                    if not re.search(rf'def {func_name}\([^)]*\):\s*"""', content):
                        content = add_docstring_to_function(content, func_name, docstring)
        
        # 변경사항이 있으면 파일 저장
        if content != original_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return True
        return False
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return False

def main():
    """메인 실행 함수"""
    project_root = Path("/home/freeksj/Workspace_Data/trade")
    
    # 처리할 파일 목록
    files_to_process = [
        # common/base
        "common/base/predictor.py",
        
        # common/data
        "common/data/loader.py",
        "common/data/preprocessor.py",
        "common/data/augmentation.py",
        "common/data/cache.py",
        
        # common/training
        "common/training/optimizer.py",
        "common/training/scheduler.py",
        "common/training/checkpoint.py",
        "common/training/early_stopping.py",
        
        # common/evaluation
        "common/evaluation/metrics.py",
        "common/evaluation/backtester.py",
        "common/evaluation/visualizer.py",
        
        # common/utils
        "common/utils/config.py",
        "common/utils/logger.py",
        "common/utils/monitor.py",
        "common/utils/registry.py",
        
        # common/api
        "common/api/rest.py",
        "common/api/websocket.py",
        
        # trade_tech
        "trade_tech/models/patch_tst.py",
        "trade_tech/data/dataset.py",
        "trade_tech/data/indicators.py",
        "trade_tech/data/features.py",
        "trade_tech/config.py",
        "trade_tech/train.py",
        "trade_tech/predict.py",
        "trade_tech/train_ddflow.py",
        
        # ddops
        "ddops/ddflow/ddflow_tracker.py",
        "ddops/airflow/dags/base_dd_pipeline.py",
        "ddops/airflow/dags/data_collection_dag.py",
        "ddops/airflow/dags/training_pipeline_dag.py",
        "ddops/airflow/dags/hyperparameter_tuning_dag.py",
        "ddops/airflow/dags/model_deployment_dag.py",
        "ddops/serving/torchserve/model_handler.py",
        "ddops/serving/scripts/model_packager.py",
        "ddops/serving/api/serving_gateway.py",
        "ddops/serving/model_serving/app.py",
        
        # pipelines
        "pipelines/training_pipeline.py",
        "pipelines/data_pipeline.py",
        
        # scripts
        "scripts/download_data.py",
        "scripts/create_sample_model.py",
        "scripts/simple_model_serving.py",
    ]
    
    updated_count = 0
    for file_path in files_to_process:
        full_path = project_root / file_path
        if full_path.exists():
            if process_file(full_path):
                updated_count += 1
                print(f"✅ Updated: {file_path}")
        else:
            print(f"⚠️ File not found: {file_path}")
    
    print(f"\n🎉 총 {updated_count}개 파일 업데이트 완료!")

if __name__ == "__main__":
    main()