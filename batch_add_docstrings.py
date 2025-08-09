#!/usr/bin/env python3
"""모든 Python 파일에 한글 docstring 일괄 추가 스크립트"""

import os
import re
import ast
from pathlib import Path
from typing import List, Tuple

def find_functions_and_classes(file_path: Path) -> List[Tuple[str, str, int]]:
    """파일에서 모든 함수와 클래스를 찾기"""
    results = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # 클래스에 docstring이 없는 경우
                if not ast.get_docstring(node):
                    results.append(('class', node.name, node.lineno))
            elif isinstance(node, ast.FunctionDef):
                # 함수에 docstring이 없는 경우
                if not ast.get_docstring(node):
                    results.append(('function', node.name, node.lineno))
    except:
        pass
    
    return results

def get_docstring_for_item(item_type: str, name: str) -> str:
    """항목에 적절한 docstring 생성"""
    
    # 클래스별 docstring 매핑
    class_docstrings = {
        # common/api
        'WebSocketManager': '웹소켓 연결 관리를 담당하는 클래스',
        'PredictionBroadcaster': '예측 결과를 브로드캐스트하는 클래스',
        'MarketDataBroadcaster': '시장 데이터를 브로드캐스트하는 클래스',
        'PredictionRequest': '예측 요청 데이터 모델',
        'PredictionResponse': '예측 응답 데이터 모델',
        'TrainingRequest': '학습 요청 데이터 모델',
        'TrainingResponse': '학습 응답 데이터 모델',
        
        # common/evaluation
        'Trade': '개별 거래 정보를 저장하는 클래스',
        'BacktestEngine': '백테스팅 엔진의 추상 기본 클래스',
        'SimpleBacktester': '간단한 백테스팅 구현 클래스',
        'VectorizedBacktester': '벡터화된 백테스팅 구현 클래스',
        'WalkForwardAnalysis': '워크포워드 분석을 수행하는 클래스',
        'Visualizer': '시각화를 위한 기본 클래스',
        'TradingVisualizer': '트레이딩 결과 시각화 클래스',
        'ModelVisualizer': '모델 성능 시각화 클래스',
        'MetricsCalculator': '다양한 평가 메트릭을 계산하는 클래스',
        'TradingMetrics': '트레이딩 관련 메트릭을 계산하는 클래스',
        'MetricsTracker': '메트릭을 추적하고 기록하는 클래스',
        
        # common/utils
        'PerformanceMonitor': '성능 모니터링을 담당하는 클래스',
        'ResourceMonitor': '시스템 리소스 모니터링 클래스',
        'TrainingMonitor': '학습 과정 모니터링 클래스',
        'ModelProfiler': '모델 프로파일링을 수행하는 클래스',
        'ConfigManager': '설정 파일을 관리하는 클래스',
        'ModelConfig': '모델 설정을 관리하는 클래스',
        'TrainingConfig': '학습 설정을 관리하는 클래스',
        'DataConfig': '데이터 설정을 관리하는 클래스',
        'ConfigValidator': '설정 유효성을 검증하는 클래스',
        'Logger': '로깅을 담당하는 기본 클래스',
        'StructuredLogger': '구조화된 로깅을 제공하는 클래스',
        'ExperimentLogger': '실험 로깅을 담당하는 클래스',
        'Registry': '컴포넌트 등록을 관리하는 기본 클래스',
        'ModelRegistry': '모델 등록을 관리하는 클래스',
        'StrategyRegistry': '전략 등록을 관리하는 클래스',
        'DatasetRegistry': '데이터셋 등록을 관리하는 클래스',
        'GlobalRegistry': '전역 레지스트리 관리 클래스',
        
        # common/data
        'DataLoader': '데이터 로딩을 위한 추상 기본 클래스',
        'CSVLoader': 'CSV 파일을 로드하는 클래스',
        'ParquetLoader': 'Parquet 파일을 로드하는 클래스',
        'JSONLoader': 'JSON 파일을 로드하는 클래스',
        'PickleLoader': 'Pickle 파일을 로드하는 클래스',
        'YahooFinanceLoader': 'Yahoo Finance에서 데이터를 로드하는 클래스',
        'DataLoaderFactory': '데이터 로더를 생성하는 팩토리 클래스',
        'UniversalDataLoader': '다양한 형식의 데이터를 로드하는 통합 클래스',
        'DataAugmenter': '데이터 증강을 위한 기본 클래스',
        'TimeSeriesAugmenter': '시계열 데이터 증강 클래스',
        'TabularAugmenter': '테이블 데이터 증강 클래스',
        'AugmentationPipeline': '증강 파이프라인을 구성하는 클래스',
        'CacheBackend': '캐시 백엔드의 추상 기본 클래스',
        'FileCache': '파일 기반 캐싱을 구현하는 클래스',
        'RedisCache': 'Redis 기반 캐싱을 구현하는 클래스',
        'DataCache': '데이터 캐싱을 관리하는 클래스',
        'DataPreprocessor': '데이터 전처리를 담당하는 클래스',
        'TimeSeriesPreprocessor': '시계열 데이터 전처리 클래스',
        
        # common/training
        'OptimizerFactory': '옵티마이저를 생성하는 팩토리 클래스',
        'LAMB': 'LAMB 옵티마이저 구현 클래스',
        'RAdam': 'RAdam 옵티마이저 구현 클래스',
        'GradientClipping': '그래디언트 클리핑을 관리하는 클래스',
        'DifferentialLearningRate': '차별적 학습률을 적용하는 클래스',
        'SchedulerFactory': '스케줄러를 생성하는 팩토리 클래스',
        'CosineAnnealingWarmRestarts': '코사인 어닐링 웜 리스타트 스케줄러',
        'PolynomialLR': '다항식 학습률 스케줄러',
        'WarmupLinearSchedule': '웜업 선형 스케줄러',
        'WarmupCosineSchedule': '웜업 코사인 스케줄러',
        'NoamScheduler': 'Noam 스케줄러 구현 클래스',
        'AdaptiveScheduler': '적응형 학습률 스케줄러',
        'SchedulerManager': '스케줄러를 관리하는 클래스',
        'EarlyStopping': '조기 종료를 구현하는 클래스',
        'AdaptiveEarlyStopping': '적응형 조기 종료 클래스',
        'MultiMetricEarlyStopping': '다중 메트릭 기반 조기 종료 클래스',
        'PatienceScheduler': '인내심 스케줄링을 관리하는 클래스',
        'ValidationPlateauHandler': '검증 정체 구간을 처리하는 클래스',
        'CheckpointManager': '체크포인트를 관리하는 클래스',
        'ModelSnapshot': '모델 스냅샷을 관리하는 클래스',
        'CheckpointResumer': '체크포인트 재개를 담당하는 클래스',
    }
    
    # 함수별 docstring 매핑
    function_docstrings = {
        'load': '데이터를 로드하여 반환',
        'save': '데이터를 파일로 저장',
        'preprocess': '데이터 전처리를 수행',
        'augment': '데이터 증강을 적용',
        'train': '모델 학습을 수행',
        'validate': '모델 검증을 수행',
        'predict': '예측을 수행하고 결과를 반환',
        'evaluate': '평가를 수행하고 메트릭을 반환',
        'forward': '순전파를 수행',
        'backward': '역전파를 수행',
        'calculate': '계산을 수행하고 결과를 반환',
        'update': '상태를 업데이트',
        'reset': '상태를 초기화',
        'get': '값을 가져와 반환',
        'set': '값을 설정',
        'create': '새로운 인스턴스를 생성',
        'register': '레지스트리에 등록',
        'log': '로그를 기록',
        'plot': '그래프를 그림',
        'visualize': '시각화를 수행',
        'monitor': '모니터링을 수행',
        'merge_configs': '여러 설정을 병합하여 반환',
        'get_logger': '로거 인스턴스를 반환',
        'register_model': '모델을 레지스트리에 등록',
        'register_strategy': '전략을 레지스트리에 등록',
        'register_dataset': '데이터셋을 레지스트리에 등록',
        'cached': '캐싱 데코레이터 함수',
    }
    
    if item_type == 'class':
        return class_docstrings.get(name, f'{name} 클래스')
    else:
        # 함수 이름에서 동사 추출
        for func_prefix, doc in function_docstrings.items():
            if name.startswith(func_prefix):
                return doc
        
        # 특정 패턴 처리
        if name.startswith('_'):
            return '내부 헬퍼 메서드'
        elif name.startswith('test_'):
            return '테스트를 수행'
        elif name.startswith('is_'):
            return '조건을 확인하고 불린 값을 반환'
        elif name.startswith('has_'):
            return '존재 여부를 확인하고 불린 값을 반환'
        elif name.endswith('_callback'):
            return '콜백 함수'
        elif name.endswith('_handler'):
            return '핸들러 함수'
        
        return f'{name} 함수'

def add_docstrings_to_file(file_path: Path) -> bool:
    """파일에 docstring 추가"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        items = find_functions_and_classes(file_path)
        if not items:
            return False
        
        # 라인 번호를 역순으로 정렬 (아래부터 수정)
        items.sort(key=lambda x: x[2], reverse=True)
        
        modified = False
        for item_type, name, lineno in items:
            # 실제 라인 인덱스 (0-based)
            idx = lineno - 1
            
            if idx < len(lines):
                line = lines[idx]
                indent = len(line) - len(line.lstrip())
                
                # docstring 생성
                docstring = get_docstring_for_item(item_type, name)
                docstring_line = ' ' * (indent + 4) + f'"""{docstring}"""\n'
                
                # 다음 라인에 docstring 삽입
                if idx + 1 < len(lines):
                    next_line = lines[idx + 1]
                    # 이미 docstring이 있는지 확인
                    if '"""' not in next_line and "'''" not in next_line:
                        lines.insert(idx + 1, docstring_line)
                        modified = True
        
        if modified:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.writelines(lines)
            return True
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
    
    return False

def main():
    """메인 실행 함수"""
    project_root = Path("/home/freeksj/Workspace_Data/trade")
    
    # 처리할 디렉토리
    directories = [
        'common/api',
        'common/base',
        'common/data',
        'common/evaluation',
        'common/training',
        'common/utils',
        'trade_tech',
        'ddops',
        'pipelines',
        'scripts',
    ]
    
    total_files = 0
    updated_files = 0
    
    for directory in directories:
        dir_path = project_root / directory
        if not dir_path.exists():
            continue
        
        # 모든 .py 파일 찾기
        for py_file in dir_path.rglob('*.py'):
            if '__pycache__' in str(py_file):
                continue
            
            total_files += 1
            if add_docstrings_to_file(py_file):
                updated_files += 1
                print(f"✅ Updated: {py_file.relative_to(project_root)}")
    
    print(f"\n🎉 작업 완료!")
    print(f"검사한 파일: {total_files}개")
    print(f"업데이트된 파일: {updated_files}개")

if __name__ == "__main__":
    main()