#!/usr/bin/env python
"""
Airflow 초기 설정 스크립트
Variables 및 Connections 자동 설정
"""

from airflow import settings
from airflow.models import Variable, Connection
from airflow.utils.db import create_session
import json
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_variables():
    """Airflow Variables 설정"""
    try:
        with open('/opt/airflow/variables.json', 'r') as f:
            variables = json.load(f)
        
        with create_session() as session:
            for key, value in variables.items():
                # 기존 Variable 확인
                existing_var = session.query(Variable).filter(Variable.key == key).first()
                
                if existing_var:
                    existing_var.val = value
                    logger.info(f"Updated variable: {key}")
                else:
                    new_var = Variable(key=key, val=value)
                    session.add(new_var)
                    logger.info(f"Created variable: {key}")
            
            session.commit()
            logger.info("All variables setup completed")
    
    except Exception as e:
        logger.error(f"Error setting up variables: {e}")

def setup_connections():
    """Airflow Connections 설정"""
    connections = [
        {
            'conn_id': 'mlflow_default',
            'conn_type': 'HTTP',
            'host': 'mlflow',
            'port': 5000,
            'schema': 'http',
        },
        {
            'conn_id': 'postgres_default',
            'conn_type': 'postgres',
            'host': 'postgres',
            'port': 5432,
            'login': 'mlops',
            'password': 'mlops123',
            'schema': 'mlflow',
        },
        {
            'conn_id': 'redis_default',
            'conn_type': 'redis',
            'host': 'redis',
            'port': 6379,
            'schema': '0',
        }
    ]
    
    try:
        with create_session() as session:
            for conn_config in connections:
                conn_id = conn_config['conn_id']
                
                # 기존 Connection 확인
                existing_conn = session.query(Connection).filter(Connection.conn_id == conn_id).first()
                
                if existing_conn:
                    # 기존 연결 업데이트
                    for key, value in conn_config.items():
                        if key != 'conn_id':
                            setattr(existing_conn, key, value)
                    logger.info(f"Updated connection: {conn_id}")
                else:
                    # 새 연결 생성
                    new_conn = Connection(**conn_config)
                    session.add(new_conn)
                    logger.info(f"Created connection: {conn_id}")
            
            session.commit()
            logger.info("All connections setup completed")
    
    except Exception as e:
        logger.error(f"Error setting up connections: {e}")

def setup_pools():
    """Airflow Pools 설정"""
    from airflow.models.pool import Pool
    
    pools = [
        {'pool': 'ml_training_pool', 'slots': 2, 'description': 'ML 모델 학습용 풀'},
        {'pool': 'data_collection_pool', 'slots': 5, 'description': '데이터 수집용 풀'},
        {'pool': 'gpu_pool', 'slots': 1, 'description': 'GPU 사용 태스크용 풀'},
    ]
    
    try:
        with create_session() as session:
            for pool_config in pools:
                pool_name = pool_config['pool']
                
                # 기존 Pool 확인
                existing_pool = session.query(Pool).filter(Pool.pool == pool_name).first()
                
                if existing_pool:
                    existing_pool.slots = pool_config['slots']
                    existing_pool.description = pool_config['description']
                    logger.info(f"Updated pool: {pool_name}")
                else:
                    new_pool = Pool(**pool_config)
                    session.add(new_pool)
                    logger.info(f"Created pool: {pool_name}")
            
            session.commit()
            logger.info("All pools setup completed")
    
    except Exception as e:
        logger.error(f"Error setting up pools: {e}")

def main():
    """메인 설정 함수"""
    logger.info("Starting Airflow setup...")
    
    # Variables 설정
    setup_variables()
    
    # Connections 설정
    setup_connections()
    
    # Pools 설정
    setup_pools()
    
    logger.info("Airflow setup completed successfully!")

if __name__ == '__main__':
    main()