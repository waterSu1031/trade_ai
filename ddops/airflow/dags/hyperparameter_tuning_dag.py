"""
Hyperparameter Tuning DAG
하이퍼파라미터 최적화 파이프라인
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.task_group import TaskGroup
from airflow.utils.dates import days_ago
from datetime import datetime, timedelta
import logging
import json
import numpy as np
from typing import List, Dict, Any

# Base Pipeline import
import sys
import os
sys.path.append('/opt/airflow')
from base_ml_pipeline import BaseMLPipeline


def generate_param_grid(**context):
    """파라미터 그리드 생성"""
    import itertools
    
    # 파라미터 공간 정의
    param_space = {
        'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
        'batch_size': [16, 32, 64],
        'dropout': [0.1, 0.2, 0.3],
        'n_heads': [4, 8, 16],
        'n_layers': [2, 3, 4],
        'patch_len': [8, 16, 24],
    }
    
    # 모든 조합 생성
    param_names = list(param_space.keys())
    param_values = list(param_space.values())
    all_combinations = list(itertools.product(*param_values))
    
    # 딕셔너리 리스트로 변환
    param_grid = []
    for combo in all_combinations[:20]:  # 처음 20개만 (전체는 너무 많음)
        params = dict(zip(param_names, combo))
        params['experiment_id'] = f"hp_{datetime.now().strftime('%Y%m%d')}_{len(param_grid)}"
        param_grid.append(params)
    
    logging.info(f"Generated {len(param_grid)} parameter combinations")
    
    # 파일로 저장
    from pathlib import Path
    grid_file = Path('/app/configs/param_grid.json')
    grid_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(grid_file, 'w') as f:
        json.dump(param_grid, f, indent=2)
    
    return str(grid_file)


def run_single_experiment(params: Dict[str, Any], **context):
    """단일 하이퍼파라미터 조합으로 실험 실행"""
    import mlflow
    import numpy as np
    from pathlib import Path
    
    try:
        import torch
        import pandas as pd
    except ImportError:
        # Docker 환경에서만 사용 가능
        torch = None
        pd = None
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    mlflow.set_experiment(f"{mlflow_config['experiment_name']}_hyperopt")
    
    with mlflow.start_run(run_name=params['experiment_id']):
        # 파라미터 로깅
        mlflow.log_params(params)
        
        # 학습 시뮬레이션 (실제로는 모델 학습)
        try:
            # 데이터 로드
            data_path = Path('/app/data/processed/AAPL')  # 예시로 AAPL 사용
            if data_path.exists():
                train_data = pd.read_csv(data_path / 'train.csv')
                val_data = pd.read_csv(data_path / 'val.csv')
                
                # 간단한 성능 시뮬레이션
                # 실제로는 PatchTST 모델을 학습시켜야 함
                base_loss = 0.05
                
                # 파라미터에 따른 성능 변화 시뮬레이션
                loss_modifier = (
                    (params['learning_rate'] - 0.001) * 10 +
                    (params['batch_size'] - 32) / 100 +
                    params['dropout'] * 0.1 +
                    (params['n_layers'] - 3) * 0.01
                )
                
                train_loss = base_loss + loss_modifier + np.random.uniform(-0.01, 0.01)
                val_loss = train_loss * 1.1 + np.random.uniform(-0.005, 0.005)
                
            else:
                # 데이터가 없는 경우 랜덤 값
                train_loss = np.random.uniform(0.03, 0.08)
                val_loss = np.random.uniform(0.04, 0.09)
                
        except Exception as e:
            logging.error(f"Error in experiment: {e}")
            train_loss = 0.1
            val_loss = 0.1
        
        # 메트릭 로깅
        metrics = {
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'rmse': float(np.sqrt(val_loss)),
            'mae': float(val_loss * 0.8),
        }
        
        mlflow.log_metrics(metrics)
        
        # 추가 아티팩트 로깅
        mlflow.log_dict(params, "params.json")
        mlflow.log_dict(metrics, "metrics.json")
        
        logging.info(f"Experiment {params['experiment_id']}: val_loss={val_loss:.4f}")
        
        return {
            'experiment_id': params['experiment_id'],
            'params': params,
            'metrics': metrics,
            'run_id': mlflow.active_run().info.run_id,
        }


def analyze_results(**context):
    """실험 결과 분석"""
    import mlflow
    from mlflow.tracking import MlflowClient
    import pandas as pd
    import numpy as np
    from pathlib import Path
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    client = MlflowClient()
    
    # 실험 가져오기
    experiment_name = f"{mlflow_config['experiment_name']}_hyperopt"
    experiment = mlflow.get_experiment_by_name(experiment_name)
    
    if not experiment:
        logging.warning(f"Experiment {experiment_name} not found")
        return None
    
    # 모든 실행 가져오기
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.val_loss ASC"]
    )
    
    if runs.empty:
        logging.warning("No runs found")
        return None
    
    # 최고 성능 파라미터 찾기
    best_run = runs.iloc[0]
    best_params = {
        col.replace('params.', ''): best_run[col] 
        for col in runs.columns 
        if col.startswith('params.')
    }
    
    # 파라미터 중요도 분석 (간단한 상관관계)
    param_importance = {}
    for param in best_params.keys():
        if f'params.{param}' in runs.columns:
            try:
                # 숫자형 파라미터만 상관관계 계산
                param_values = pd.to_numeric(runs[f'params.{param}'], errors='coerce')
                if not param_values.isna().all():
                    correlation = param_values.corr(runs['metrics.val_loss'])
                    param_importance[param] = abs(correlation)
            except:
                pass
    
    # 결과 정리
    analysis_results = {
        'total_experiments': len(runs),
        'best_run_id': best_run['run_id'],
        'best_val_loss': best_run['metrics.val_loss'],
        'best_params': best_params,
        'param_importance': param_importance,
        'top_5_runs': runs.head(5)[['run_id', 'metrics.val_loss']].to_dict('records'),
    }
    
    # 결과 저장
    results_file = Path('/app/results/hyperopt_results.json')
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_file, 'w') as f:
        json.dump(analysis_results, f, indent=2, default=str)
    
    logging.info(f"Analysis completed. Best val_loss: {analysis_results['best_val_loss']:.4f}")
    
    return analysis_results


def create_best_model(**context):
    """최적 파라미터로 최종 모델 생성"""
    import mlflow
    import json
    from pathlib import Path
    
    # 분석 결과 가져오기
    analysis_results = context['task_instance'].xcom_pull(task_ids='analyze_results')
    
    if not analysis_results:
        logging.warning("No analysis results found")
        return None
    
    best_params = analysis_results['best_params']
    
    # MLflow 설정
    mlflow_config = context['task_instance'].xcom_pull(task_ids='get_mlflow_config')
    mlflow.set_tracking_uri(mlflow_config['tracking_uri'])
    mlflow.set_experiment(mlflow_config['experiment_name'])
    
    with mlflow.start_run(run_name="best_hyperopt_model"):
        # 최적 파라미터로 모델 학습
        mlflow.log_params(best_params)
        mlflow.log_param('optimization_method', 'grid_search')
        mlflow.log_param('n_trials', analysis_results['total_experiments'])
        
        # 실제 모델 학습 (여기서는 시뮬레이션)
        try:
            from trade_tech.models.patch_tst import PatchTST
            
            model_config = {
                'seq_len': 336,
                'pred_len': 96,
                'n_features': 20,  # 예시
                'patch_len': int(best_params.get('patch_len', 16)),
                'd_model': 128,
                'n_heads': int(best_params.get('n_heads', 8)),
                'n_layers': int(best_params.get('n_layers', 3)),
                'd_ff': 256,
                'dropout': float(best_params.get('dropout', 0.2)),
            }
            
            model = PatchTST(model_config)
            
            # 모델 저장
            mlflow.pytorch.log_model(
                model,
                artifact_path="optimized_model",
                registered_model_name="PatchTST_Optimized"
            )
            
        except ImportError:
            logging.warning("PatchTST module not found, skipping model creation")
            model = None
        
        # 최적화 결과 저장
        mlflow.log_dict(analysis_results, "optimization_results.json")
        
        # 메트릭 로깅
        mlflow.log_metrics({
            'best_val_loss': analysis_results['best_val_loss'],
            'n_experiments': analysis_results['total_experiments'],
        })
        
        logging.info("Best model created with optimized hyperparameters")
        
        return mlflow.active_run().info.run_id


# DAG 정의
class HyperparameterTuningPipeline(BaseMLPipeline):
    """하이퍼파라미터 최적화 파이프라인"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__(
            dag_id='hyperparameter_tuning_pipeline',
            description='하이퍼파라미터 그리드 서치 및 최적화',
            schedule_interval='@weekly',  # 주간 실행
            tags=['hyperopt', 'tuning', 'optimization']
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
            
            # 파라미터 그리드 생성
            generate_grid = PythonOperator(
                task_id='generate_param_grid',
                python_callable=generate_param_grid,
                provide_context=True,
            )
            
            # 병렬 실험 실행
            with TaskGroup('run_experiments') as experiment_group:
                # 파라미터 그리드 로드 및 실험 실행
                def create_experiment_tasks():
                    """동적으로 실험 태스크 생성"""
                    grid_file = "{{ task_instance.xcom_pull(task_ids='generate_param_grid') }}"
                    
                    # 실제로는 파일을 읽어서 태스크 생성
                    # 여기서는 예시로 5개만 생성
                    experiment_tasks = []
                    for i in range(5):
                        task = PythonOperator(
                            task_id=f'experiment_{i}',
                            python_callable=run_single_experiment,
                            op_kwargs={
                                'params': {
                                    'learning_rate': 0.001 * (i + 1),
                                    'batch_size': 32,
                                    'dropout': 0.1 + i * 0.05,
                                    'n_heads': 8,
                                    'n_layers': 3,
                                    'patch_len': 16,
                                    'experiment_id': f'exp_{i}'
                                }
                            },
                            provide_context=True,
                        )
                        experiment_tasks.append(task)
                    
                    return experiment_tasks
                
                # 실험 태스크 생성
                experiments = create_experiment_tasks()
            
            # 결과 분석
            analyze = PythonOperator(
                task_id='analyze_results',
                python_callable=analyze_results,
                provide_context=True,
            )
            
            # 최적 모델 생성
            create_best = PythonOperator(
                task_id='create_best_model',
                python_callable=create_best_model,
                provide_context=True,
            )
            
            # 결과 리포트 생성
            generate_report = BashOperator(
                task_id='generate_report',
                bash_command="""
                echo "Hyperparameter Optimization Report" > /app/results/report.txt
                echo "=================================" >> /app/results/report.txt
                echo "Date: $(date)" >> /app/results/report.txt
                cat /app/results/hyperopt_results.json >> /app/results/report.txt
                """,
            )
            
            # 정리
            cleanup = self.create_cleanup_task()
            
            # 알림
            notification = self.create_notification_task()
            
            # 태스크 순서 정의
            [get_mlflow_config, get_model_config] >> generate_grid
            generate_grid >> experiment_group >> analyze
            analyze >> create_best >> generate_report
            generate_report >> cleanup >> notification


# DAG 인스턴스 생성
hyperopt_pipeline = HyperparameterTuningPipeline()
hyperopt_pipeline.build()
dag = hyperopt_pipeline.dag