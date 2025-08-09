# AI-Powered Trading MLOps System

IBKR(Interactive Brokers) 연동 AI 자동매매 시스템의 학습 및 실험 플랫폼

## 📋 시스템 개요

이 프로젝트는 **실제 매매가 아닌 모델 학습 및 실험**에 중점을 둔 완전한 MLOps 파이프라인입니다.

### 🎯 주요 특징

- **🤖 최신 AI 모델**: PatchTST (Patch-based Time Series Transformer) 사용
- **📊 완전 자동화**: 데이터 수집 → 학습 → 평가 → 배포까지 자동화
- **🐳 컨테이너화**: Docker 기반 마이크로서비스 아키텍처
- **📈 실시간 모니터링**: Prometheus + Grafana 대시보드
- **🔄 CI/CD 파이프라인**: Airflow 기반 워크플로우 오케스트레이션
- **⚡ GPU 지원**: CUDA 12.1 최적화
- **📦 모델 관리**: MLflow 기반 실험 추적 및 모델 레지스트리

## 🏗️ 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────┐
│                    Trading MLOps System                     │
├─────────────────┬─────────────────┬─────────────────────────┤
│   Data Layer    │  Compute Layer  │    Serving Layer        │
│                 │                 │                         │
│ • Yahoo Finance │ • Airflow DAGs  │ • TorchServe            │
│ • PostgreSQL    │ • MLflow        │ • FastAPI Gateway       │
│ • Redis Cache   │ • Jupyter Lab   │ • Model Registry        │
│                 │                 │                         │
├─────────────────┼─────────────────┼─────────────────────────┤
│                 Infrastructure Layer                        │
│                                                             │
│ • Docker Compose                                            │
│ • Prometheus + Grafana                                      │
│ • Auto Scaling                                              │
│ • CUDA GPU Support                                          │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 빠른 시작

### 전제 조건

- Docker & Docker Compose
- NVIDIA GPU + CUDA 12.1
- 16GB+ RAM 권장
- 100GB+ 디스크 공간

### 1단계: 저장소 클론
```bash
git clone <repository-url>
cd trade
```

### 2단계: 환경 설정
```bash
# 환경 변수 설정
cp .env.example .env
# .env 파일을 편집하여 설정 조정

# GPU 드라이버 확인
nvidia-smi
```

### 3단계: 서비스 시작

**개발 환경 (권장):**
```bash
# 개발 환경 시작 (DDflow, PostgreSQL, Redis만)
./start-all.sh dev
# 또는
make up-dev

# 서비스 확인
docker-compose -f docker-compose.dev.yml ps

# 로그 확인
docker-compose -f docker-compose.dev.yml logs -f
```

**운영 환경 (전체 스택):**
```bash
# 운영 환경 시작 (모든 서비스)
./start-all.sh prd
# 또는
make up-prd

# 서비스 확인
docker-compose -f docker-compose.prd.yml ps

# 로그 확인
docker-compose -f docker-compose.prd.yml logs -f
```

### 4단계: 웹 UI 접근

**개발 환경 (dev):**
| 서비스 | URL | 계정 |
|--------|-----|------|
| DDflow | http://localhost:25000 | - |
| PostgreSQL | localhost:25432 | ddops/ddops2024 |
| Redis | localhost:26379 | - |

**운영 환경 (prd):**
| 서비스 | URL | 계정 |
|--------|-----|------|
| DDflow | http://localhost:25000 | - |
| Airflow | http://localhost:28080 | ddadmin/ddadmin2024 |
| Jupyter | http://localhost:28888 | token: ddtrading2024 |
| Model Serving | http://localhost:28090 | - |
| API Gateway | http://localhost:28000 | - |
| PostgreSQL | localhost:25432 | ddops/ddops2024 |
| Redis | localhost:26379 | - |

## 📁 프로젝트 구조

```
trade/
├── 📂 configs/                     # 설정 파일
│   ├── data_config.yaml           # 데이터 설정
│   └── model_config.yaml          # 모델 설정
├── 📂 data/                        # 데이터 저장소
│   ├── raw/                       # 원시 데이터
│   ├── processed/                 # 전처리된 데이터
│   └── artifacts/                 # 학습 아티팩트
├── 📂 mlops/                       # MLOps 인프라
│   ├── 📂 airflow/                # Airflow DAGs
│   │   ├── dags/
│   │   │   ├── base_ml_pipeline.py
│   │   │   ├── data_collection_dag.py
│   │   │   ├── training_pipeline_dag.py
│   │   │   ├── hyperparameter_tuning_dag.py
│   │   │   └── model_deployment_dag.py
│   │   └── config/
│   ├── 📂 serving/                # 모델 서빙
│   │   ├── torchserve/           # TorchServe 핸들러
│   │   ├── api/                  # FastAPI 게이트웨이
│   │   └── scripts/              # 배포 스크립트
│   ├── 📂 monitoring/            # 모니터링
│   │   ├── prometheus/
│   │   └── grafana/
│   └── 📂 optimization/          # 자동 최적화
├── 📂 pipelines/                  # ML 파이프라인
│   ├── data_pipeline.py
│   └── training_pipeline.py
├── 📂 trade_tech/                 # 핵심 모델
│   └── models/
│       └── patch_tst.py          # PatchTST 구현
└── 📂 tests/                      # 테스트
    ├── test_airflow_dags.py
    ├── test_serving_system.py
    └── test_full_system_integration.py
```

## 🔄 워크플로우

### 1. 데이터 수집 파이프라인
```
Yahoo Finance API → 원시 데이터 → 기술적 지표 생성 → 데이터 검증 → DVC 커밋
```

### 2. 모델 학습 파이프라인
```
데이터 로드 → PatchTST 학습 → MLflow 로깅 → 모델 평가 → 성능 임계값 확인
```

### 3. 자동 배포 파이프라인
```
성능 검증 → Staging 승급 → 테스트 → Production 배포 → 헬스체크 → 롤백(필요시)
```

## 🧪 테스트 및 검증

### 전체 시스템 통합 테스트
```bash
python test_full_system_integration.py
```

### 개별 컴포넌트 테스트
```bash
# Airflow DAGs 테스트
python test_airflow_dags.py

# 서빙 시스템 테스트
python test_serving_system.py
```

### 성능 벤치마크
```bash
# 자동 최적화 실행
python mlops/optimization/auto_scaling.py --mode optimize

# 연속 모니터링
python mlops/optimization/auto_scaling.py --mode scale --continuous
```

## 📊 모니터링 및 알림

### Grafana 대시보드

- **시스템 메트릭**: CPU, 메모리, GPU 사용률
- **모델 성능**: 추론 지연시간, 처리량
- **파이프라인 상태**: DAG 성공률, 실행 시간
- **비즈니스 메트릭**: 예측 정확도, 모델 드리프트

### 알림 설정

```yaml
# mlops/monitoring/config/alertmanager.yml
receivers:
- name: 'slack-notifications'
  slack_configs:
  - api_url: 'YOUR_SLACK_WEBHOOK'
    title: 'MLOps Alert'
    text: '{{ range .Alerts }}{{ .Annotations.summary }}{{ end }}'
```

## 🔧 설정 및 커스터마이징

### 모델 설정 변경
```yaml
# configs/model_config.yaml
model:
  type: "patch_tst"
  seq_len: 336      # 입력 시퀀스 길이
  pred_len: 96      # 예측 길이
  patch_len: 16     # 패치 크기
  d_model: 128      # 모델 차원
  n_heads: 8        # 어텐션 헤드 수
  n_layers: 3       # 레이어 수
```

### 자동 스케일링 설정
```json
{
  "scaling_rules": [
    {
      "service_name": "serving-gateway",
      "min_instances": 1,
      "max_instances": 5,
      "scale_up_threshold": 70.0,
      "scale_down_threshold": 30.0,
      "metric_type": "cpu"
    }
  ]
}
```

## 🚨 문제 해결

### 일반적인 문제

1. **GPU 메모리 부족**
   ```bash
   # 배치 크기 줄이기
   export CUDA_VISIBLE_DEVICES=0
   # configs/model_config.yaml에서 batch_size 조정
   ```

2. **컨테이너 시작 실패**
   ```bash
   # 로그 확인
   docker-compose logs [service-name]
   
   # 권한 문제 해결
   sudo chown -R $USER:$USER data/
   ```

3. **Airflow DAG 오류**
   ```bash
   # DAG 구문 확인
   python -m py_compile mlops/airflow/dags/[dag-file].py
   
   # 변수 설정
   python mlops/airflow/setup_airflow.py
   ```

### 성능 최적화

1. **추론 속도 향상**
   - TorchServe 워커 수 증가
   - 배치 추론 활성화
   - 모델 양자화 적용

2. **메모리 사용량 감소**
   - 그래디언트 체크포인팅 활성화
   - 혼합 정밀도 훈련 사용
   - 데이터 로더 워커 수 조정

## 📚 추가 리소스

### 참고 문서
- [PatchTST 논문](https://arxiv.org/abs/2211.14730)
- [MLflow 문서](https://mlflow.org/docs/latest/)
- [Airflow 가이드](https://airflow.apache.org/docs/)
- [TorchServe 설명서](https://pytorch.org/serve/)

### 커뮤니티
- GitHub Issues: 버그 리포트 및 기능 요청
- Discussions: 일반적인 질문 및 토론

## 📄 라이센스

MIT License - 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

## 🤝 기여

1. 이슈를 생성하여 버그나 개선사항을 보고
2. Fork 후 feature 브랜치 생성
3. 변경사항 커밋 및 테스트
4. Pull Request 생성

---

## ⚠️ 주의사항

- **이 시스템은 실제 거래가 아닌 학습 및 연구 목적입니다**
- **실제 자금 투입 전 충분한 백테스팅과 검증이 필요합니다**
- **금융 투자에는 항상 위험이 따르므로 신중한 판단이 필요합니다**

---

<div align="center">
Made with ❤️ for ML Engineers and Traders
</div>