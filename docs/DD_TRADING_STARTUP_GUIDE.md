# 🚀 DD Trading System 실행 가이드

## 📍 시스템 시작점 및 실행 방법

### 1️⃣ **메인 시작점: Docker Compose**
DD Trading 시스템은 **Docker Compose 기반 마이크로서비스 아키텍처**로 구성되어 있습니다.

```bash
# 시스템 전체 시작 (권장)
docker-compose up -d

# 또는 Makefile 사용 (더 편리함)
make up
```

### 2️⃣ **서비스별 접속 포인트**

시스템 시작 후 다음 URL로 접속 가능:

| 서비스 | URL | 용도 | 인증 정보 |
|--------|-----|------|-----------|
| **DDflow UI** | http://localhost:25000 | 실험 추적 및 모델 관리 | 인증 없음 |
| **Airflow UI** | http://localhost:28080 | 파이프라인 관리 | ddadmin / ddadmin2024 |
| **Jupyter Lab** | http://localhost:28888 | 개발 및 실험 | token: ddtrading2024 |
| **Model Serving API** | http://localhost:28090 | PatchTST 모델 예측 | API Key 필요 |
| **API Gateway** | http://localhost:28000 | 통합 API 진입점 | 서비스별 인증 |

### 3️⃣ **실행 순서 및 의존성**

```mermaid
graph LR
    A[PostgreSQL] --> B[Redis]
    B --> C[DDflow]
    C --> D[Airflow Init]
    D --> E[Airflow Webserver]
    D --> F[Airflow Scheduler]
    C --> G[Model Serving]
    C --> H[Jupyter]
    G --> I[API Gateway]
```

## 🎯 주요 실행 시나리오

### **시나리오 1: 전체 시스템 시작**
```bash
# 1. 기존 컨테이너 정리
docker-compose down --volumes --remove-orphans

# 2. 전체 시스템 시작
docker-compose up -d

# 3. 상태 확인
docker-compose ps

# 4. 로그 모니터링
docker-compose logs -f
```

### **시나리오 2: 개발 환경만 시작**
```bash
# 핵심 서비스만 시작 (DB, Cache, DDflow, Jupyter)
docker-compose up -d postgres redis ddflow jupyter

# Jupyter에서 개발
# http://localhost:28888 접속
```

### **시나리오 3: 모델 학습 실행**

#### 방법 1: Jupyter Notebook에서
```python
# Jupyter Lab (http://localhost:28888) 접속 후
from trade_tech.train_ddflow import train_model
from configs.config import load_config

config = load_config('configs/model_config.yaml')
results = train_model(
    symbol='AAPL',
    epochs=100,
    batch_size=8
)
```

#### 방법 2: Airflow DAG로
```bash
# Airflow UI (http://localhost:28080) 접속
# 'patchtst_training_pipeline' DAG 활성화
# Manual Trigger 클릭
```

#### 방법 3: Docker 컨테이너에서 직접
```bash
docker exec -it trade_dd_jupyter python /app/trade_tech/train_ddflow.py \
    --symbol AAPL \
    --epochs 100 \
    --experiment-name "PatchTST-Trading-Experiments"
```

### **시나리오 4: 모델 서빙 테스트**
```bash
# 예측 API 호출
curl -X POST http://localhost:28090/predict \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "AAPL",
    "context_length": 336,
    "prediction_length": 96
  }'
```

## 🛠️ 유용한 명령어

### **Makefile 명령어**
```bash
make help      # 도움말 표시
make build     # Docker 이미지 빌드
make up        # 서비스 시작
make down      # 서비스 중지
make logs      # 로그 보기
make clean     # 완전 정리
make dev       # 개발 환경만 시작
make test      # 시스템 테스트
```

### **Docker Compose 직접 명령**
```bash
# 특정 서비스만 시작
docker-compose up -d ddflow

# 서비스 재시작
docker-compose restart ddflow

# 특정 서비스 로그
docker-compose logs -f ddflow

# 서비스 스케일링
docker-compose up -d --scale airflow-worker=3
```

## 📊 시스템 모니터링

### **헬스체크 확인**
```bash
# 모든 서비스 헬스 상태
docker-compose ps

# DDflow 헬스체크
curl http://localhost:25000/health

# Model Serving 헬스체크
curl http://localhost:28090/health

# API Gateway 서비스 상태
curl http://localhost:28000/services/status
```

### **리소스 사용량 모니터링**
```bash
# 컨테이너별 리소스 사용량
docker stats

# 특정 컨테이너 상세 정보
docker inspect trade_dd_ddflow
```

## 🔧 문제 해결

### **포트 충돌 해결**
```bash
# 사용 중인 포트 확인
sudo lsof -i :25000
sudo lsof -i :28080

# 포트 변경 필요시 .env 파일 수정
vim .env
# DDFLOW_TRACKING_URI 포트 변경
```

### **메모리 부족**
```bash
# Docker 리소스 증가
docker system prune -a
docker volume prune

# swap 메모리 추가 (Linux)
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

### **빌드 실패**
```bash
# 캐시 없이 재빌드
docker-compose build --no-cache ddflow

# 특정 단계부터 재빌드
docker-compose build --no-cache --build-arg BUILDKIT_INLINE_CACHE=1 ddflow
```

## 📝 핵심 파일 위치

| 파일/디렉토리 | 경로 | 설명 |
|--------------|------|------|
| **진입점** | `docker-compose.yml` | 시스템 오케스트레이션 |
| **환경설정** | `.env` | 환경변수 설정 |
| **DDflow 추적** | `trade_tech/train_ddflow.py` | 모델 학습 스크립트 |
| **Airflow DAGs** | `ddops/airflow/dags/` | 파이프라인 정의 |
| **모델 서빙** | `ddops/serving/model_serving/app.py` | FastAPI 서빙 앱 |
| **API Gateway** | `ddops/serving/api/serving_gateway.py` | 통합 게이트웨이 |

## 🚦 시작 체크리스트

- [ ] Docker와 Docker Compose 설치 확인
- [ ] `.env` 파일 환경변수 설정
- [ ] 포트 25000, 26379, 25432, 28080, 28888, 28090, 28000 사용 가능 확인
- [ ] 최소 8GB RAM 여유 공간
- [ ] (선택) GPU 드라이버 및 CUDA 설치 (GPU 사용시)

## 🎯 Quick Start (5분 안에 시작하기)

```bash
# 1. 프로젝트 디렉토리로 이동
cd /home/freeksj/Workspace_Data/trade

# 2. 시스템 시작
make up

# 3. 상태 확인 (모든 서비스가 'Up' 상태인지 확인)
docker-compose ps

# 4. DDflow UI 접속
open http://localhost:25000

# 5. Jupyter Lab에서 샘플 모델 학습
open http://localhost:28888
# 새 노트북에서:
# !python /app/scripts/create_sample_model.py

# 완료! 🎉
```

이제 DD Trading 시스템이 실행 중입니다!