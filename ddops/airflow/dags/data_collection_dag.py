"""
Data Collection DAG
일일 데이터 수집 및 전처리 파이프라인
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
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


def fetch_symbol_data(symbol: str, **context):
    """개별 심볼 데이터 수집"""
    import yfinance as yf
    import pandas as pd
    from pathlib import Path
    
    # 설정 가져오기
    data_config = context['task_instance'].xcom_pull(task_ids='get_data_config')
    
    logging.info(f"Fetching data for {symbol}")
    
    # Yahoo Finance에서 데이터 수집
    ticker = yf.Ticker(symbol)
    df = ticker.history(
        start=data_config['start_date'],
        end=data_config['end_date'],
        interval=data_config['interval']
    )
    
    if df.empty:
        raise ValueError(f"No data found for {symbol}")
    
    # 데이터 저장
    output_dir = Path(f'/app/data/raw/{symbol}')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f"{datetime.now().strftime('%Y%m%d')}.csv"
    df.to_csv(output_file)
    
    logging.info(f"Saved {len(df)} rows for {symbol} to {output_file}")
    
    return {
        'symbol': symbol,
        'rows': len(df),
        'file': str(output_file),
        'start_date': str(df.index.min()),
        'end_date': str(df.index.max())
    }


def process_symbol_data(symbol: str, **context):
    """심볼 데이터 전처리 및 특징 생성"""
    import pandas as pd
    import numpy as np
    from pathlib import Path
    
    logging.info(f"Processing data for {symbol}")
    
    # 최신 원시 데이터 읽기
    raw_dir = Path(f'/app/data/raw/{symbol}')
    latest_file = sorted(raw_dir.glob('*.csv'))[-1]
    df = pd.read_csv(latest_file, index_col=0, parse_dates=True)
    
    # 기술적 지표 추가
    # 이동평균
    for period in [5, 10, 20, 50]:
        df[f'MA_{period}'] = df['Close'].rolling(window=period).mean()
        df[f'Volume_MA_{period}'] = df['Volume'].rolling(window=period).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands
    rolling_mean = df['Close'].rolling(window=20).mean()
    rolling_std = df['Close'].rolling(window=20).std()
    df['BB_upper'] = rolling_mean + (rolling_std * 2)
    df['BB_lower'] = rolling_mean - (rolling_std * 2)
    
    # 변동성
    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(window=20).std()
    
    # NaN 처리
    df = df.ffill().bfill()
    
    # 데이터 분할 (70% train, 15% val, 15% test)
    n = len(df)
    train_size = int(n * 0.7)
    val_size = int(n * 0.15)
    
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:train_size + val_size]
    test_df = df.iloc[train_size + val_size:]
    
    # 처리된 데이터 저장
    output_dir = Path(f'/app/data/processed/{symbol}')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df.to_csv(output_dir / 'train.csv')
    val_df.to_csv(output_dir / 'val.csv')
    test_df.to_csv(output_dir / 'test.csv')
    
    logging.info(f"Processed data for {symbol}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    
    return {
        'symbol': symbol,
        'train_rows': len(train_df),
        'val_rows': len(val_df),
        'test_rows': len(test_df),
        'features': list(df.columns)
    }


def validate_all_data(**context):
    """모든 심볼 데이터 검증"""
    from pathlib import Path
    import pandas as pd
    
    data_config = context['task_instance'].xcom_pull(task_ids='get_data_config')
    symbols = json.loads(data_config['symbols'])
    
    validation_results = []
    
    for symbol in symbols:
        processed_dir = Path(f'/app/data/processed/{symbol}')
        
        if not processed_dir.exists():
            validation_results.append({
                'symbol': symbol,
                'status': 'FAILED',
                'error': 'Directory not found'
            })
            continue
        
        # 각 분할 데이터 검증
        for split in ['train', 'val', 'test']:
            file_path = processed_dir / f'{split}.csv'
            if not file_path.exists():
                validation_results.append({
                    'symbol': symbol,
                    'split': split,
                    'status': 'FAILED',
                    'error': 'File not found'
                })
                continue
            
            df = pd.read_csv(file_path)
            
            # 기본 검증
            if df.empty:
                validation_results.append({
                    'symbol': symbol,
                    'split': split,
                    'status': 'FAILED',
                    'error': 'Empty dataframe'
                })
            elif df.isnull().sum().sum() > df.shape[0] * df.shape[1] * 0.1:  # 10% 이상 NaN
                validation_results.append({
                    'symbol': symbol,
                    'split': split,
                    'status': 'WARNING',
                    'error': 'Too many NaN values'
                })
            else:
                validation_results.append({
                    'symbol': symbol,
                    'split': split,
                    'status': 'OK',
                    'rows': len(df),
                    'columns': len(df.columns)
                })
    
    # 결과 요약
    failed = [r for r in validation_results if r.get('status') == 'FAILED']
    if failed:
        raise ValueError(f"Data validation failed: {failed}")
    
    warnings = [r for r in validation_results if r.get('status') == 'WARNING']
    if warnings:
        logging.warning(f"Data validation warnings: {warnings}")
    
    return validation_results


def update_data_catalog(**context):
    """데이터 카탈로그 업데이트"""
    import json
    from pathlib import Path
    from datetime import datetime
    
    catalog_file = Path('/app/data/catalog.json')
    
    # 기존 카탈로그 로드
    if catalog_file.exists():
        with open(catalog_file, 'r') as f:
            catalog = json.load(f)
    else:
        catalog = {}
    
    # 수집 결과 가져오기
    data_config = context['task_instance'].xcom_pull(task_ids='get_data_config')
    symbols = json.loads(data_config['symbols'])
    
    for symbol in symbols:
        fetch_result = context['task_instance'].xcom_pull(task_ids=f'fetch_data.fetch_{symbol}')
        process_result = context['task_instance'].xcom_pull(task_ids=f'process_data.process_{symbol}')
        
        catalog[symbol] = {
            'last_updated': datetime.now().isoformat(),
            'fetch_result': fetch_result,
            'process_result': process_result
        }
    
    # 카탈로그 저장
    with open(catalog_file, 'w') as f:
        json.dump(catalog, f, indent=2)
    
    logging.info(f"Updated data catalog with {len(catalog)} symbols")
    return catalog


# DAG 정의
class DataCollectionPipeline(BaseMLPipeline):
    """데이터 수집 파이프라인"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__(
            dag_id='data_collection_pipeline',
            description='일일 데이터 수집 및 전처리',
            schedule_interval='0 1 * * *',  # 매일 오전 1시
            tags=['data', 'collection', 'preprocessing']
        )
    
    def build(self):
        """DAG 구성"""
        
        with self.dag:
            # 설정 가져오기
            get_mlflow_config = PythonOperator(
                task_id='get_mlflow_config',
                python_callable=lambda: self.get_mlflow_config(),
            )
            
            get_data_config = PythonOperator(
                task_id='get_data_config',
                python_callable=lambda: self.get_data_config(),
            )
            
            # 데이터 수집 태스크 그룹
            with TaskGroup('fetch_data') as fetch_group:
                # 동적으로 심볼별 태스크 생성
                symbols = json.loads(self.get_data_config()['symbols'])
                
                fetch_tasks = []
                for symbol in symbols:
                    fetch_task = PythonOperator(
                        task_id=f'fetch_{symbol}',
                        python_callable=fetch_symbol_data,
                        op_args=[symbol],
                        provide_context=True,
                    )
                    fetch_tasks.append(fetch_task)
            
            # 데이터 처리 태스크 그룹
            with TaskGroup('process_data') as process_group:
                process_tasks = []
                for symbol in symbols:
                    process_task = PythonOperator(
                        task_id=f'process_{symbol}',
                        python_callable=process_symbol_data,
                        op_args=[symbol],
                        provide_context=True,
                    )
                    process_tasks.append(process_task)
            
            # 데이터 검증
            validate_data = PythonOperator(
                task_id='validate_data',
                python_callable=validate_all_data,
                provide_context=True,
            )
            
            # 데이터 카탈로그 업데이트
            update_catalog = PythonOperator(
                task_id='update_catalog',
                python_callable=update_data_catalog,
                provide_context=True,
            )
            
            # DVC 커밋 (선택적)
            dvc_commit = BashOperator(
                task_id='dvc_commit',
                bash_command="""
                cd /app && \
                dvc add data/processed && \
                git add data/processed.dvc && \
                git commit -m "Update processed data $(date +%Y%m%d)" || true
                """,
                trigger_rule='none_failed',
            )
            
            # 정리
            cleanup = self.create_cleanup_task()
            
            # 알림
            notification = self.create_notification_task()
            
            # 태스크 순서 정의
            [get_mlflow_config, get_data_config] >> fetch_group >> process_group
            process_group >> validate_data >> update_catalog
            update_catalog >> [dvc_commit, cleanup] >> notification


# DAG 인스턴스 생성
data_collection_dag = DataCollectionPipeline()
data_collection_dag.build()
dag = data_collection_dag.dag