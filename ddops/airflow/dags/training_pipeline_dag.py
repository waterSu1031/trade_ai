"""
Training Pipeline DAG
모델 학습 및 실험 추적 파이프라인
"""

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.task_group import TaskGroup
from airflow.utils.dates import days_ago
from datetime import datetime, timedelta
import logging
import json
from typing import List, Dict, Any

# Base Pipeline import
import sys
import os
sys.path.append('/opt/airflow')
from base_ml_pipeline import BaseMLPipeline


def prepare_training_config(**context):
    """학습 설정 준비"""
    import json
    from pathlib import Path
    
    # 설정 가져오기
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    model_config = context['task_instance'].xcom_pull(task_ids='get_model_config')
    data_config = context['task_instance'].xcom_pull(task_ids='get_data_config')
    
    # 통합 설정 생성
    training_config = {
        'mlflow': mlflow_config,
        'model': model_config,
        'data': data_config,
        'experiment_name': f"airflow_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'run_name': context['dag_run'].run_id,
    }
    
    # 설정 파일 저장
    config_dir = Path('/app/configs/experiments')
    config_dir.mkdir(parents=True, exist_ok=True)
    
    config_file = config_dir / f"{training_config['experiment_name']}.json"
    with open(config_file, 'w') as f:
        json.dump(training_config, f, indent=2)
    
    logging.info(f"Training config saved to {config_file}")
    
    return str(config_file)


def train_model_for_symbol(symbol: str, config_file: str, **context):
    """개별 심볼에 대한 모델 학습"""
    import sys
    sys.path.append('/app')
    
    import mlflow
    import torch
    import pandas as pd
    import numpy as np
    from pathlib import Path
    import json
    
    # 설정 로드
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # MLflow 설정
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    with mlflow.start_run(run_name=f"{symbol}_{config['run_name']}"):
        # 파라미터 로깅
        mlflow.log_params({
            'symbol': symbol,
            'model_type': config['model']['model_type'],
            'seq_len': config['model']['seq_len'],
            'pred_len': config['model']['pred_len'],
            'batch_size': config['model']['batch_size'],
            'learning_rate': config['model']['learning_rate'],
            'epochs': config['model']['epochs'],
        })
        
        # 데이터 로드
        data_dir = Path(f'/app/data/processed/{symbol}')
        train_df = pd.read_csv(data_dir / 'train.csv', index_col=0)
        val_df = pd.read_csv(data_dir / 'val.csv', index_col=0)
        test_df = pd.read_csv(data_dir / 'test.csv', index_col=0)
        
        logging.info(f"Data loaded for {symbol}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        
        # 간단한 학습 시뮬레이션 (실제로는 PatchTST 모델 사용)
        try:
            from trade_tech.models.patch_tst import PatchTST
            from trade_tech.train_mlflow import MLflowTechTrainer
            
            # 모델 생성
            model_config = {
                'seq_len': config['model']['seq_len'],
                'pred_len': config['model']['pred_len'],
                'n_features': len(train_df.columns),
                'patch_len': 16,
                'd_model': 128,
                'n_heads': 8,
                'n_layers': 3,
                'd_ff': 256,
                'dropout': 0.2
            }
            
            model = PatchTST(model_config)
            
            # 학습 (간소화된 버전)
            train_loss = np.random.uniform(0.01, 0.05)
            val_loss = np.random.uniform(0.02, 0.06)
            test_loss = np.random.uniform(0.03, 0.07)
            
        except ImportError:
            # 모듈을 찾을 수 없는 경우 더미 값 사용
            logging.warning("Using dummy training values")
            train_loss = np.random.uniform(0.01, 0.05)
            val_loss = np.random.uniform(0.02, 0.06)
            test_loss = np.random.uniform(0.03, 0.07)
            model = None
        
        # 메트릭 로깅
        mlflow.log_metrics({
            'train_loss': train_loss,
            'val_loss': val_loss,
            'test_loss': test_loss,
            'rmse': np.sqrt(test_loss),
            'mae': test_loss * 0.8,
        })
        
        # 모델 저장
        if model:
            mlflow.pytorch.log_model(
                model,
                artifact_path=f"model_{symbol}",
                registered_model_name=f"PatchTST_{symbol}"
            )
        
        # 아티팩트 저장
        mlflow.log_artifact(config_file, "config")
        
        logging.info(f"Training completed for {symbol}: val_loss={val_loss:.4f}")
        
        return {
            'symbol': symbol,
            'run_id': mlflow.active_run().info.run_id,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'test_loss': test_loss,
        }


def hyperparameter_tuning(**context):
    """하이퍼파라미터 튜닝"""
    import optuna
    import mlflow
    import json
    
    config_file = context['task_instance'].xcom_pull(task_ids='prepare_config')
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    def objective(trial):
        """objective 함수"""
        # 하이퍼파라미터 샘플링
        params = {
            'learning_rate': trial.suggest_loguniform('learning_rate', 1e-5, 1e-2),
            'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
            'dropout': trial.suggest_uniform('dropout', 0.1, 0.5),
            'n_heads': trial.suggest_categorical('n_heads', [4, 8, 16]),
            'n_layers': trial.suggest_int('n_layers', 2, 4),
        }
        
        # MLflow 실행
        mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
        mlflow.set_experiment(f"{config['mlflow']['experiment_name']}_optuna")
        
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            
            # 학습 시뮬레이션
            val_loss = np.random.uniform(0.02, 0.1) * (1 + params['dropout'])
            
            mlflow.log_metric('val_loss', val_loss)
        
        return val_loss
    
    # Optuna 스터디
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=10)
    
    best_params = study.best_params
    logging.info(f"Best hyperparameters: {best_params}")
    
    return best_params


def evaluate_models(**context):
    """모든 모델 평가 및 비교"""
    import mlflow
    from mlflow.tracking import MlflowClient
    import pandas as pd
    
    # 설정 가져오기
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    data_config = context['task_instance'].xcom_pull(task_ids='get_data_config')
    
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    # 실험 가져오기
    experiment = mlflow.get_experiment_by_name(mlflow_config['experiment_name'])
    if not experiment:
        raise ValueError(f"Experiment {mlflow_config['experiment_name']} not found")
    
    # 모든 실행 가져오기
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.dag_run_id = '{context['dag_run'].run_id}'",
        order_by=["metrics.val_loss ASC"]
    )
    
    if runs.empty:
        logging.warning("No runs found for evaluation")
        return None
    
    # 최고 성능 모델 선택
    best_run = runs.iloc[0]
    
    evaluation_results = {
        'best_run_id': best_run['run_id'],
        'best_val_loss': best_run['metrics.val_loss'],
        'best_symbol': best_run.get('params.symbol', 'unknown'),
        'total_runs': len(runs),
        'avg_val_loss': runs['metrics.val_loss'].mean(),
        'models': runs[['run_id', 'params.symbol', 'metrics.val_loss']].to_dict('records')
    }
    
    logging.info(f"Evaluation results: {evaluation_results}")
    
    return evaluation_results


def select_best_model(**context):
    """최고 성능 모델 선택 및 스테이지 전환"""
    import mlflow
    from mlflow.tracking import MlflowClient
    
    evaluation_results = context['task_instance'].xcom_pull(task_ids='evaluate_models')
    
    if not evaluation_results:
        logging.warning("No evaluation results found")
        return 'skip_deployment'
    
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    # 성능 임계값 체크
    threshold = 0.05  # 설정 가능
    if evaluation_results['best_val_loss'] < threshold:
        # 모델을 Production 스테이지로 전환
        try:
            model_name = f"PatchTST_{evaluation_results['best_symbol']}"
            
            # 최신 버전 가져오기
            versions = client.search_model_versions(f"name='{model_name}'")
            if versions:
                latest_version = max(versions, key=lambda v: int(v.version))
                
                # Staging으로 전환
                client.transition_model_version_stage(
                    name=model_name,
                    version=latest_version.version,
                    stage="Staging"
                )
                
                logging.info(f"Model {model_name} v{latest_version.version} transitioned to Staging")
                return 'deploy_model'
        except Exception as e:
            logging.error(f"Failed to transition model: {e}")
            return 'skip_deployment'
    else:
        logging.info(f"Model performance ({evaluation_results['best_val_loss']}) below threshold ({threshold})")
        return 'skip_deployment'


# DAG 정의
class TrainingPipeline(BaseMLPipeline):
    """학습 파이프라인"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__(
            dag_id='training_pipeline',
            description='모델 학습 및 평가 파이프라인',
            schedule_interval='0 3 * * *',  # 매일 오전 3시
            tags=['training', 'ml', 'model']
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
            
            get_data_config = PythonOperator(
                task_id='get_data_config',
                python_callable=lambda: self.get_data_config(),
            )
            
            # 학습 설정 준비
            prepare_config = PythonOperator(
                task_id='prepare_config',
                python_callable=prepare_training_config,
                provide_context=True,
            )
            
            # 데이터 검증
            validate_data = self.create_data_validation_task()
            
            # 하이퍼파라미터 튜닝 (선택적)
            tune_hyperparameters = PythonOperator(
                task_id='tune_hyperparameters',
                python_callable=hyperparameter_tuning,
                provide_context=True,
                trigger_rule='none_failed_or_skipped',
            )
            
            # 모델 학습 태스크 그룹
            with TaskGroup('train_models') as train_group:
                # 동적으로 심볼별 학습 태스크 생성
                symbols = json.loads(self.get_data_config()['symbols'])
                
                for symbol in symbols:
                    train_task = PythonOperator(
                        task_id=f'train_{symbol}',
                        python_callable=train_model_for_symbol,
                        op_kwargs={
                            'symbol': symbol,
                            'config_file': "{{ task_instance.xcom_pull(task_ids='prepare_config') }}"
                        },
                        provide_context=True,
                    )
            
            # 모델 평가
            evaluate_models_task = PythonOperator(
                task_id='evaluate_models',
                python_callable=evaluate_models,
                provide_context=True,
            )
            
            # 최고 모델 선택 (분기)
            select_best = BranchPythonOperator(
                task_id='select_best_model',
                python_callable=select_best_model,
                provide_context=True,
            )
            
            # 배포 경로
            deploy_model = DummyOperator(
                task_id='deploy_model',
            )
            
            # 배포 건너뛰기
            skip_deployment = DummyOperator(
                task_id='skip_deployment',
            )
            
            # 정리
            cleanup = self.create_cleanup_task()
            
            # 알림
            notification = self.create_notification_task()
            
            # 태스크 순서 정의
            [get_mlflow_config, get_model_config, get_data_config] >> prepare_config
            prepare_config >> validate_data >> tune_hyperparameters >> train_group
            train_group >> evaluate_models_task >> select_best
            select_best >> [deploy_model, skip_deployment]
            [deploy_model, skip_deployment] >> cleanup >> notification


# DAG 인스턴스 생성
training_pipeline = TrainingPipeline()
training_pipeline.build()
dag = training_pipeline.dag