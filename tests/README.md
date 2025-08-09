# DD Trading System - 테스트 스위트

## 📁 테스트 구조

```
tests/
├── unit/               # 단위 테스트
├── integration/        # 통합 테스트
├── test_airflow_dags.py      # Airflow DAG 테스트
├── test_ddflow_integration.py # DDflow 통합 테스트
├── test_fastapi_system.py     # FastAPI 시스템 테스트
├── test_full_system_integration.py # 전체 시스템 통합 테스트
└── test_serving_system.py     # 모델 서빙 테스트
```

## 🚀 테스트 실행 방법

### 전체 테스트 실행
```bash
# Docker 환경에서 실행
docker exec -it trade_dd_jupyter pytest /app/tests -v

# 로컬에서 실행 (Python 환경 필요)
pytest tests/ -v
```

### 개별 테스트 실행
```bash
# DDflow 통합 테스트
python tests/test_ddflow_integration.py

# FastAPI 시스템 테스트
python tests/test_fastapi_system.py

# Airflow DAG 테스트
python tests/test_airflow_dags.py
```

### 테스트 커버리지 확인
```bash
pytest tests/ --cov=trade_tech --cov=ddops --cov-report=html
```

## 📊 테스트 결과 파일

- `fastapi_test_results.json`: FastAPI 시스템 테스트 결과
- `integration_test_results.json`: 통합 테스트 결과

## ✅ 테스트 체크리스트

- [ ] 단위 테스트 통과
- [ ] DDflow 통합 테스트 통과
- [ ] Airflow DAG 검증 통과
- [ ] FastAPI 엔드포인트 테스트 통과
- [ ] 모델 서빙 테스트 통과
- [ ] 전체 시스템 통합 테스트 통과