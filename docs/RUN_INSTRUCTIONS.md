# 🚀 ML Pipeline 실행 가이드

## Phase 3 검증 완료 ✅

### 검증 결과
- ✅ 모든 파일 구조 정상
- ✅ Docker 설정 유효
- ✅ 설정 파일 정상
- ⚠️ Python 패키지는 Docker 내에서 실행 (로컬 설치 불필요)

## 실행 방법

### 1. Docker 환경 시작
```bash
# Docker 서비스 시작
make up

# 또는 개별 명령
docker-compose up -d
```

### 2. 서비스 접속
- **MLflow UI**: http://localhost:5000
- **Airflow UI**: http://localhost:8080 (admin/admin)
- **Jupyter**: http://localhost:8888 (token: mlops2024)

### 3. 학습 실행 (Docker 내부)

#### 옵션 1: Jupyter 노트북에서 실행
1. http://localhost:8888 접속
2. 새 노트북 생성
3. 다음 코드 실행:
```python
from pipelines.training_pipeline import TrainingPipeline, TrainingConfig

config = TrainingConfig(
    symbol='AAPL',
    start_date='2020-01-01', 
    end_date='2024-01-01',
    epochs=10
)

pipeline = TrainingPipeline(config)
results = pipeline.run()
```

#### 옵션 2: Docker exec로 실행
```bash
# MLflow 컨테이너에서 실행
docker exec -it ml-mlflow python /app/trade_tech/train_mlflow.py --symbol AAPL --epochs 10
```

#### 옵션 3: 로컬에서 Docker의 MLflow 서버 사용
```bash
# 로컬에 필요 패키지 설치 (선택사항)
pip install -r requirements-base.txt

# MLflow 서버는 Docker 사용
export MLFLOW_TRACKING_URI=http://localhost:5000
python trade_tech/train_mlflow.py --symbol AAPL --epochs 10
```

### 4. 로그 확인
```bash
# 모든 서비스 로그
make logs

# 특정 서비스 로그
docker-compose logs -f mlflow
docker-compose logs -f airflow-webserver
```

### 5. 서비스 중지
```bash
make down
```

## 문제 해결

### Python 패키지 오류
- 로컬에서 "No module named 'mlflow'" 등의 오류는 정상입니다
- Docker 컨테이너 내에서 실행하면 모든 패키지가 설치되어 있습니다

### 포트 충돌
- 이미 사용 중인 포트가 있다면 docker-compose.yml에서 포트 변경

### GPU 사용
- GPU 사용시: `docker-compose --profile gpu up`
- NVIDIA Docker runtime 필요

## 다음 단계
- Phase 4: Airflow DAG 작성 및 자동화
- Phase 5: TorchServe 모델 서빙
- Phase 6: 통합 테스트