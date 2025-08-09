"""
Base DD Pipeline DAG
모든 DD 파이프라인 DAG의 기본 클래스
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.utils.dates import days_ago
from airflow.utils.task_group import TaskGroup
from airflow.models import Variable
from datetime import datetime, timedelta
import logging
from typing import Dict, Any, List, Optional
import json
import os


class BaseDDPipeline:
    """DD 파이프라인 기본 클래스"""
    
    def __init__(self,
        """내부 헬퍼 메서드"""
                 dag_id: str,
                 description: str,
                 schedule_interval: str = '@daily',
                 start_date: datetime = None,
                 tags: List[str] = None,
                 default_args: Dict[str, Any] = None):
        
        self.dag_id = dag_id
        self.description = description
        self.schedule_interval = schedule_interval
        self.start_date = start_date or days_ago(1)
        self.tags = tags or ['dd-pipeline']
        
        # 기본 DAG 인자
        self.default_args = default_args or {
            'owner': 'dd-team',
            'depends_on_past': False,
            'email': ['ml-team@example.com'],
            'email_on_failure': True,
            'email_on_retry': False,
            'retries': 2,
            'retry_delay': timedelta(minutes=5),
            'execution_timeout': timedelta(hours=2),
        }
        
        # DAG 생성
        self.dag = DAG(
            dag_id=self.dag_id,
            description=self.description,
            default_args=self.default_args,
            schedule_interval=self.schedule_interval,
            start_date=self.start_date,
            tags=self.tags,
            catchup=False,
            max_active_runs=1,
        )
        
        self.logger = logging.getLogger(__name__)
    
    def get_mlflow_config(self) -> Dict[str, str]:
        """MLflow 설정 가져오기"""
        return {
            'tracking_uri': Variable.get('mlflow_tracking_uri', 'http://mlflow:5000'),
            'experiment_name': Variable.get('mlflow_experiment_name', 'airflow-experiments'),
        }
    
    def get_data_config(self) -> Dict[str, Any]:
        """데이터 설정 가져오기"""
        return {
            'symbols': Variable.get('trading_symbols', '["AAPL", "GOOGL", "MSFT"]'),
            'start_date': Variable.get('data_start_date', '2020-01-01'),
            'end_date': Variable.get('data_end_date', '2024-01-01'),
            'interval': Variable.get('data_interval', '1d'),
        }
    
    def get_model_config(self) -> Dict[str, Any]:
        """모델 설정 가져오기"""
        return {
            'model_type': Variable.get('model_type', 'patch_tst'),
            'seq_len': int(Variable.get('seq_len', '336')),
            'pred_len': int(Variable.get('pred_len', '96')),
            'batch_size': int(Variable.get('batch_size', '32')),
            'epochs': int(Variable.get('epochs', '50')),
            'learning_rate': float(Variable.get('learning_rate', '0.001')),
        }
    
    def create_data_validation_task(self) -> PythonOperator:
        """데이터 검증 태스크 생성"""
        
        def validate_data(**context):
            """데이터 검증 함수"""
            import pandas as pd
            from pathlib import Path
            
            data_config = context['task_instance'].xcom_pull(task_ids='get_data_config')
            
            # 데이터 경로 확인
            data_path = Path('/app/data/processed')
            if not data_path.exists():
                raise ValueError(f"Data path {data_path} does not exist")
            
            # 각 심볼 데이터 검증
            symbols = json.loads(data_config['symbols'])
            for symbol in symbols:
                symbol_path = data_path / symbol
                if not symbol_path.exists():
                    logging.warning(f"No data for symbol {symbol}")
                    continue
                
                # 데이터 파일 확인
                for file_name in ['train.csv', 'val.csv', 'test.csv']:
                    file_path = symbol_path / file_name
                    if file_path.exists():
                        df = pd.read_csv(file_path)
                        logging.info(f"{symbol}/{file_name}: {len(df)} rows")
                        
                        # 기본 검증
                        if df.empty:
                            raise ValueError(f"Empty dataframe: {file_path}")
                        if df.isnull().sum().sum() > 0:
                            logging.warning(f"NULL values found in {file_path}")
                    else:
                        raise FileNotFoundError(f"Missing file: {file_path}")
            
            return True
        
        return PythonOperator(
            task_id='validate_data',
            python_callable=validate_data,
            provide_context=True,
            dag=self.dag,
        )
    
    def create_model_evaluation_task(self) -> PythonOperator:
        """모델 평가 태스크 생성"""
        
        def evaluate_model(**context):
            """모델 평가 함수"""
            import mlflow
            from mlflow.tracking import MlflowClient
            
            mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
            mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
            
            client = MlflowClient()
            
            # 최신 실행 가져오기
            experiment = mlflow.get_experiment_by_name(mlflow_config['experiment_name'])
            if not experiment:
                raise ValueError(f"Experiment {mlflow_config['experiment_name']} not found")
            
            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["start_time DESC"],
                max_results=1
            )
            
            if runs.empty:
                raise ValueError("No runs found")
            
            latest_run = runs.iloc[0]
            
            # 메트릭 평가
            metrics = {
                'run_id': latest_run['run_id'],
                'val_loss': latest_run.get('metrics.val_loss', float('inf')),
                'test_rmse': latest_run.get('metrics.test_rmse', float('inf')),
                'test_mae': latest_run.get('metrics.test_mae', float('inf')),
            }
            
            logging.info(f"Model evaluation: {metrics}")
            
            # 성능 기준 체크
            threshold_val_loss = float(Variable.get('threshold_val_loss', '0.05'))
            if metrics['val_loss'] < threshold_val_loss:
                metrics['deploy'] = True
                logging.info(f"Model meets deployment criteria (val_loss < {threshold_val_loss})")
            else:
                metrics['deploy'] = False
                logging.info(f"Model does not meet deployment criteria")
            
            return metrics
        
        return PythonOperator(
            task_id='evaluate_model',
            python_callable=evaluate_model,
            provide_context=True,
            dag=self.dag,
        )
    
    def create_notification_task(self, task_id: str = 'send_notification') -> PythonOperator:
        """알림 태스크 생성"""
        
        def send_notification(**context):
            """알림 전송 함수"""
            import requests
            
            # Slack webhook URL (Variable에서 가져오기)
            slack_webhook = Variable.get('slack_webhook_url', None)
            if not slack_webhook:
                logging.info("Slack webhook not configured, skipping notification")
                return
            
            # 이전 태스크 결과 가져오기
            evaluation_result = context['task_instance'].xcom_pull(task_ids='evaluate_model')
            
            # 메시지 구성
            message = {
                'text': f"ML Pipeline Completed - {self.dag_id}",
                'attachments': [{
                    'color': 'good' if evaluation_result.get('deploy') else 'warning',
                    'fields': [
                        {'title': 'Run ID', 'value': evaluation_result.get('run_id'), 'short': True},
                        {'title': 'Val Loss', 'value': f"{evaluation_result.get('val_loss', 0):.4f}", 'short': True},
                        {'title': 'Test RMSE', 'value': f"{evaluation_result.get('test_rmse', 0):.4f}", 'short': True},
                        {'title': 'Deploy', 'value': '✅' if evaluation_result.get('deploy') else '❌', 'short': True},
                    ]
                }]
            }
            
            # Slack 전송
            response = requests.post(slack_webhook, json=message)
            if response.status_code != 200:
                logging.error(f"Failed to send Slack notification: {response.text}")
            else:
                logging.info("Notification sent successfully")
        
        return PythonOperator(
            task_id=task_id,
            python_callable=send_notification,
            provide_context=True,
            trigger_rule='none_failed',
            dag=self.dag,
        )
    
    def create_cleanup_task(self) -> BashOperator:
        """정리 태스크 생성"""
        return BashOperator(
            task_id='cleanup',
            bash_command="""
            echo "Cleaning up temporary files..."
            find /tmp -name "*.tmp" -mtime +1 -delete
            find /app/logs -name "*.log" -mtime +7 -delete
            echo "Cleanup completed"
            """,
            dag=self.dag,
            trigger_rule='none_failed',
        )
    
    def create_docker_task(self, 
                          task_id: str,
                          image: str,
                          command: str,
                          environment: Dict[str, str] = None) -> DockerOperator:
        """Docker 태스크 생성"""
        return DockerOperator(
            task_id=task_id,
            image=image,
            command=command,
            environment=environment or {},
            docker_url='unix://var/run/docker.sock',
            network_mode='dd_network',
            auto_remove=True,
            dag=self.dag,
        )


# Helper functions for common tasks
def check_data_freshness(**context):
    """데이터 최신성 체크"""
    from datetime import datetime, timedelta
    import os
    
    data_path = '/app/data/raw'
    max_age_hours = 24
    
    for root, dirs, files in os.walk(data_path):
        for file in files:
            file_path = os.path.join(root, file)
            file_age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(file_path))
            
            if file_age > timedelta(hours=max_age_hours):
                logging.warning(f"Stale data found: {file_path} (age: {file_age})")
                return False
    
    return True


def log_pipeline_metrics(**context):
    """파이프라인 메트릭 로깅"""
    import time
    
    task_instance = context['task_instance']
    dag_run = context['dag_run']
    
    metrics = {
        'dag_id': dag_run.dag_id,
        'run_id': dag_run.run_id,
        'execution_date': str(dag_run.execution_date),
        'start_time': str(dag_run.start_date),
        'end_time': str(datetime.now()),
        'duration': (datetime.now() - dag_run.start_date).total_seconds() if dag_run.start_date else 0,
        'state': dag_run.state,
    }
    
    logging.info(f"Pipeline metrics: {json.dumps(metrics, indent=2)}")
    
    # Redis에 메트릭 저장 (선택적)
    try:
        import redis
        r = redis.Redis(host='redis', port=6379, db=0)
        r.hset(f"pipeline_metrics:{dag_run.run_id}", mapping=metrics)
        r.expire(f"pipeline_metrics:{dag_run.run_id}", 86400 * 7)  # 7일 보관
    except Exception as e:
        logging.warning(f"Failed to save metrics to Redis: {e}")
    
    return metrics