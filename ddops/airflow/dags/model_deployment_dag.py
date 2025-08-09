"""
Model Deployment DAG
모델 배포 자동화 파이프라인
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.http import SimpleHttpOperator
from airflow.utils.task_group import TaskGroup
from airflow.utils.dates import days_ago
from airflow.sensors.http_sensor import HttpSensor
from datetime import datetime, timedelta
import logging
import json
import time
from typing import List, Dict, Any
import mlflow
from mlflow.tracking import MlflowClient

# Base Pipeline import
import sys
import os
sys.path.append('/opt/airflow')
from base_ml_pipeline import BaseMLPipeline


def check_model_performance(**context):
    """새로운 모델 성능 확인"""
    import mlflow
    from mlflow.tracking import MlflowClient
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    # 최신 실험에서 최고 성능 모델 찾기
    experiment = mlflow.get_experiment_by_name(mlflow_config['experiment_name'])
    if not experiment:
        raise ValueError(f"Experiment {mlflow_config['experiment_name']} not found")
    
    # 최근 24시간 내 실행들 확인
    recent_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"attribute.start_time >= '{int((datetime.now() - timedelta(days=1)).timestamp() * 1000)}'",
        order_by=["metrics.val_loss ASC"],
        max_results=10
    )
    
    if recent_runs.empty:
        logging.info("No recent runs found, skipping deployment")
        return {"deploy": False, "reason": "no_recent_runs"}
    
    best_run = recent_runs.iloc[0]
    best_val_loss = best_run['metrics.val_loss']
    
    # 현재 프로덕션 모델과 비교
    deployment_threshold = float(context['task_instance'].xcom_pull(task_ids='get_model_config')['threshold_val_loss'])
    
    logging.info(f"Best recent model val_loss: {best_val_loss}")
    logging.info(f"Deployment threshold: {deployment_threshold}")
    
    if best_val_loss < deployment_threshold:
        # 현재 프로덕션 모델과 비교
        try:
            production_models = client.get_latest_versions("PatchTST_Production", stages=["Production"])
            if production_models:
                prod_run = client.get_run(production_models[0].run_id)
                prod_val_loss = prod_run.data.metrics.get('val_loss', float('inf'))
                
                if best_val_loss < prod_val_loss * 0.95:  # 5% 개선
                    deploy_decision = True
                    reason = f"performance_improvement: {prod_val_loss:.4f} -> {best_val_loss:.4f}"
                else:
                    deploy_decision = False
                    reason = f"insufficient_improvement: {prod_val_loss:.4f} -> {best_val_loss:.4f}"
            else:
                deploy_decision = True
                reason = "no_production_model"
        except:
            deploy_decision = True
            reason = "no_production_model_fallback"
    else:
        deploy_decision = False
        reason = f"performance_below_threshold: {best_val_loss:.4f} > {deployment_threshold}"
    
    result = {
        "deploy": deploy_decision,
        "reason": reason,
        "best_run_id": best_run['run_id'],
        "val_loss": best_val_loss,
        "run_name": best_run.get('tags.mlflow.runName', 'unnamed')
    }
    
    logging.info(f"Deployment decision: {result}")
    return result


def promote_model_to_staging(**context):
    """모델을 Staging으로 승격"""
    import mlflow
    from mlflow.tracking import MlflowClient
    
    # 성능 확인 결과 가져오기
    performance_check = context['task_instance'].xcom_pull(task_ids='check_model_performance')
    
    if not performance_check.get('deploy', False):
        logging.info("Skipping model promotion")
        return {"status": "skipped", "reason": performance_check.get('reason')}
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    best_run_id = performance_check['best_run_id']
    
    # 모델을 Model Registry에 등록
    model_uri = f"runs:/{best_run_id}/model"
    model_name = "PatchTST_Production"
    
    try:
        # 모델 등록
        model_version = mlflow.register_model(model_uri, model_name)
        logging.info(f"Registered model version: {model_version.version}")
        
        # Staging으로 전환
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging",
            archive_existing_versions=False
        )
        
        # 모델 설명 업데이트
        client.update_model_version(
            name=model_name,
            version=model_version.version,
            description=f"Auto-deployed model with val_loss: {performance_check['val_loss']:.4f}"
        )
        
        return {
            "status": "success",
            "model_name": model_name,
            "version": model_version.version,
            "stage": "Staging",
            "val_loss": performance_check['val_loss']
        }
        
    except Exception as e:
        logging.error(f"Failed to promote model: {e}")
        return {"status": "failed", "error": str(e)}


def run_staging_tests(**context):
    """Staging 환경에서 모델 테스트"""
    import requests
    import time
    
    # 모델 승격 결과 가져오기
    promotion_result = context['task_instance'].xcom_pull(task_ids='promote_to_staging')
    
    if promotion_result.get('status') != 'success':
        logging.info("Skipping staging tests - no model promoted")
        return {"status": "skipped"}
    
    model_name = promotion_result['model_name']
    version = promotion_result['version']
    
    # 패키징 및 배포
    try:
        # 모델 패키징
        package_cmd = f"""
        cd /app/mlops/serving && \
        python scripts/model_packager.py \
            --model-name {model_name} \
            --version {version} \
            --deploy
        """
        
        import subprocess
        result = subprocess.run(package_cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Packaging failed: {result.stderr}")
        
        logging.info("Model packaged and deployed to TorchServe")
        
        # 서빙 테스트 대기
        time.sleep(30)
        
        # 테스트 요청들
        test_cases = [
            {
                "symbol": "AAPL",
                "timerange": {
                    "start": "2023-01-01",
                    "end": "2024-01-01",
                    "interval": "1d"
                }
            },
            {
                "symbol": "GOOGL",
                "timerange": {
                    "start": "2023-06-01", 
                    "end": "2024-01-01",
                    "interval": "1d"
                }
            }
        ]
        
        test_results = []
        
        for test_case in test_cases:
            try:
                # API 게이트웨이를 통한 테스트
                response = requests.post(
                    "http://serving-gateway:8000/predict",
                    json=test_case,
                    headers={"Authorization": "Bearer demo-token"},
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    test_results.append({
                        "symbol": test_case["symbol"],
                        "status": "success",
                        "prediction_length": len(result.get("predictions", [])),
                        "processing_time": result.get("processing_time_ms", 0)
                    })
                else:
                    test_results.append({
                        "symbol": test_case["symbol"],
                        "status": "failed",
                        "error": response.text
                    })
                    
            except Exception as e:
                test_results.append({
                    "symbol": test_case["symbol"],
                    "status": "failed",
                    "error": str(e)
                })
        
        # 결과 평가
        successful_tests = [r for r in test_results if r["status"] == "success"]
        
        if len(successful_tests) >= len(test_cases) * 0.8:  # 80% 성공률
            return {
                "status": "passed",
                "test_results": test_results,
                "success_rate": len(successful_tests) / len(test_cases)
            }
        else:
            return {
                "status": "failed",
                "test_results": test_results,
                "success_rate": len(successful_tests) / len(test_cases)
            }
            
    except Exception as e:
        logging.error(f"Staging tests failed: {e}")
        return {"status": "failed", "error": str(e)}


def promote_to_production(**context):
    """Staging 테스트 통과 후 Production으로 승격"""
    import mlflow
    from mlflow.tracking import MlflowClient
    
    # 테스트 결과 확인
    test_result = context['task_instance'].xcom_pull(task_ids='run_staging_tests')
    
    if test_result.get('status') != 'passed':
        logging.info("Skipping production promotion - staging tests failed")
        return {"status": "skipped", "reason": "staging_tests_failed"}
    
    # 모델 정보 가져오기
    promotion_result = context['task_instance'].xcom_pull(task_ids='promote_to_staging')
    model_name = promotion_result['model_name']
    version = promotion_result['version']
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    try:
        # 현재 프로덕션 모델을 Archived로 전환
        current_production = client.get_latest_versions(model_name, stages=["Production"])
        if current_production:
            client.transition_model_version_stage(
                name=model_name,
                version=current_production[0].version,
                stage="Archived"
            )
            logging.info(f"Archived previous production model v{current_production[0].version}")
        
        # 새 모델을 Production으로 승격
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production"
        )
        
        # 배포 메타데이터 업데이트
        client.set_model_version_tag(
            name=model_name,
            version=version,
            key="deployment_date",
            value=datetime.now().isoformat()
        )
        
        client.set_model_version_tag(
            name=model_name,
            version=version,
            key="deployment_method",
            value="automated_pipeline"
        )
        
        return {
            "status": "success",
            "model_name": model_name,
            "version": version,
            "stage": "Production",
            "previous_version": current_production[0].version if current_production else None
        }
        
    except Exception as e:
        logging.error(f"Production promotion failed: {e}")
        return {"status": "failed", "error": str(e)}


def update_serving_endpoints(**context):
    """서빙 엔드포인트 업데이트"""
    
    prod_result = context['task_instance'].xcom_pull(task_ids='promote_to_production')
    
    if prod_result.get('status') != 'success':
        logging.info("Skipping endpoint update - no production promotion")
        return {"status": "skipped"}
    
    try:
        # 프로덕션 모델로 서빙 업데이트
        model_name = prod_result['model_name']
        version = prod_result['version']
        
        # TorchServe에 새 모델 배포
        package_cmd = f"""
        cd /app/mlops/serving && \
        python scripts/model_packager.py \
            --model-name {model_name} \
            --version {version} \
            --deploy
        """
        
        import subprocess
        result = subprocess.run(package_cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Production deployment failed: {result.stderr}")
        
        # 로드밸런서 설정 업데이트 (실제 환경에서는 K8s, Docker Swarm 등)
        logging.info("Production endpoints updated successfully")
        
        return {
            "status": "success",
            "model_name": model_name,
            "version": version,
            "deployment_time": datetime.now().isoformat()
        }
        
    except Exception as e:
        logging.error(f"Endpoint update failed: {e}")
        return {"status": "failed", "error": str(e)}


def rollback_deployment(**context):
    """배포 롤백"""
    import mlflow
    from mlflow.tracking import MlflowClient
    
    logging.info("Executing deployment rollback")
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    try:
        model_name = "PatchTST_Production"
        
        # 아카이브된 모델 중 가장 최근 것을 프로덕션으로 복구
        archived_models = client.get_latest_versions(model_name, stages=["Archived"])
        
        if archived_models:
            rollback_version = archived_models[0]
            
            # 현재 실패한 모델을 아카이브
            current_production = client.get_latest_versions(model_name, stages=["Production"])
            if current_production:
                client.transition_model_version_stage(
                    name=model_name,
                    version=current_production[0].version,
                    stage="Archived"
                )
            
            # 이전 모델을 프로덕션으로 복구
            client.transition_model_version_stage(
                name=model_name,
                version=rollback_version.version,
                stage="Production"
            )
            
            logging.info(f"Rollback completed to version {rollback_version.version}")
            return {"status": "success", "rollback_version": rollback_version.version}
        
        else:
            logging.warning("No archived model found for rollback")
            return {"status": "no_rollback_target"}
            
    except Exception as e:
        logging.error(f"Rollback failed: {e}")
        return {"status": "failed", "error": str(e)}


# DAG 정의
class ModelDeploymentPipeline(BaseMLPipeline):
    """모델 배포 파이프라인"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__(
            dag_id='model_deployment_pipeline',
            description='자동 모델 배포 및 승급 파이프라인',
            schedule_interval='0 4 * * *',  # 매일 오전 4시 (학습 후)
            tags=['deployment', 'production', 'automation'],
            catchup=False
        )
    
    def build(self):
        """DAG 구성"""
        
        with self.dag:
            # 설정 가져오기
            get_mlflow_config = PythonOperator(
                task_id='get_mlflow_config',
                python_callable=lambda: self.get_mlflow_config(),
            )
            
            get_model_config = PythonOperator(
                task_id='get_model_config',
                python_callable=lambda: self.get_model_config(),
            )
            
            # 모델 성능 확인
            check_performance = PythonOperator(
                task_id='check_model_performance',
                python_callable=check_model_performance,
                provide_context=True,
            )
            
            # Staging 승격
            promote_staging = PythonOperator(
                task_id='promote_to_staging',
                python_callable=promote_model_to_staging,
                provide_context=True,
            )
            
            # Staging 테스트
            staging_tests = PythonOperator(
                task_id='run_staging_tests',
                python_callable=run_staging_tests,
                provide_context=True,
            )
            
            # Production 승격
            promote_production = PythonOperator(
                task_id='promote_to_production',
                python_callable=promote_to_production,
                provide_context=True,
            )
            
            # 서빙 엔드포인트 업데이트
            update_endpoints = PythonOperator(
                task_id='update_serving_endpoints',
                python_callable=update_serving_endpoints,
                provide_context=True,
            )
            
            # 배포 후 검증
            post_deployment_test = HttpSensor(
                task_id='post_deployment_validation',
                http_conn_id='serving_gateway',
                endpoint='/health',
                request_params={},
                poke_interval=30,
                timeout=300,
                mode='poke',
                trigger_rule='none_failed'
            )
            
            # 실패시 롤백
            rollback = PythonOperator(
                task_id='rollback_deployment',
                python_callable=rollback_deployment,
                provide_context=True,
                trigger_rule='one_failed'
            )
            
            # 정리
            cleanup = self.create_cleanup_task()
            
            # 알림
            notification = self.create_notification_task()
            
            # 태스크 순서 정의
            [get_mlflow_config, get_model_config] >> check_performance
            check_performance >> promote_staging >> staging_tests
            staging_tests >> promote_production >> update_endpoints
            update_endpoints >> post_deployment_test >> cleanup >> notification
            
            # 실패시 롤백
            [promote_staging, staging_tests, promote_production, update_endpoints] >> rollback


# DAG 인스턴스 생성
deployment_pipeline = ModelDeploymentPipeline()
deployment_pipeline.build()
dag = deployment_pipeline.dag