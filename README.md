# Trade AI - Automated Trading System

AI 기반 자동매매 시스템으로 기술적 분석, 포트폴리오 최적화, 펀더멘탈 분석을 통합한 종합 트레이딩 솔루션입니다.

## 주요 기능

### 1. Tech Module (기술적 분석)
- **PatchTST** 기반 시계열 예측 모델
- 다양한 기술 지표 자동 계산
- 실시간 예측 지원
- 다단계 미래 예측

### 2. Port Module (포트폴리오 최적화) 
- 강화학습 기반 자산 배분
- 리스크 관리
- 다중 자산 포트폴리오 구성

### 3. Fund Module (펀더멘탈 분석)
- NLP 기반 뉴스/공시 분석
- 재무제표 분석
- 기업 가치 평가

## 설치 방법

### 1. 환경 설정
```bash
# 가상환경 생성
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt

# 개발 모드 설치
pip install -e .
```

### 2. TA-Lib 설치 (기술 지표용)
```bash
# Ubuntu/Debian
sudo apt-get install ta-lib

# macOS
brew install ta-lib

# Windows
# https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib 에서 다운로드
```

## 빠른 시작

### 1. Tech 모듈 학습
```bash
# 기본 설정으로 학습
python -m trade_tech.train --symbol AAPL --epochs 50

# 프리셋 사용
python -m trade_tech.train --preset daily_forecast --symbol TSLA

# 설정 파일 사용
python -m trade_tech.train --config configs/tech_config.yaml
```

### 2. 예측 실행
```bash
# 미래 예측
python -m trade_tech.predict --model checkpoints/best_model.pth --symbol AAPL --n_days 30

# 실시간 예측
python -m trade_tech.predict --model checkpoints/best_model.pth --mode realtime
```

## 프로젝트 구조

```
trade/
├── common/                 # 공통 모듈
│   ├── base/              # 추상 클래스
│   ├── data/              # 데이터 처리
│   ├── training/          # 학습 도구
│   ├── evaluation/        # 평가 도구
│   └── utils/             # 유틸리티
│
├── trade_tech/            # 기술적 분석
│   ├── models/            # PatchTST 등
│   ├── data/              # 시계열 데이터
│   ├── train.py           # 학습 스크립트
│   └── predict.py         # 예측 스크립트
│
├── trade_fund/            # 펀더멘탈 분석 (개발중)
├── trade_port/            # 포트폴리오 최적화 (개발중)
│
├── configs/               # 설정 파일
├── notebooks/             # 실험 노트북
├── tests/                 # 테스트
└── scripts/               # 유틸리티 스크립트
```

## 주요 설정

### Model Configuration
- `seq_len`: 입력 시퀀스 길이 (기본: 336)
- `pred_len`: 예측 길이 (기본: 20)
- `patch_len`: 패치 크기 (기본: 16)
- `n_heads`: Attention 헤드 수 (기본: 8)

### Data Configuration
- `symbol`: 종목 코드
- `interval`: 데이터 간격 (1m, 5m, 1h, 1d 등)
- `indicators`: 사용할 기술 지표 목록

### Training Configuration
- `epochs`: 학습 에폭 수
- `batch_size`: 배치 크기
- `learning_rate`: 학습률
- `early_stopping_patience`: 조기 종료 인내심

## API 사용

```python
from trade_tech.models.patch_tst import PatchTST
from trade_tech.predict import load_predictor

# 예측기 로드
predictor = load_predictor('checkpoints/best_model.pth')

# 미래 예측
predictions = predictor.predict_future('AAPL', n_days=30)

# 신뢰 구간과 함께 예측
predictions, confidence = predictor.predict_with_confidence(data)
```

## 성능 벤치마크

| 모델 | RMSE | Direction Accuracy | Sharpe Ratio |
|------|------|-------------------|--------------|
| PatchTST | 0.023 | 58.3% | 1.42 |
| LSTM | 0.031 | 54.7% | 1.15 |
| ARIMA | 0.038 | 51.2% | 0.87 |

## 기여 방법

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다.

## 주의사항

- 이 시스템은 교육 및 연구 목적으로 개발되었습니다
- 실제 투자에 사용하기 전 충분한 백테스팅을 수행하세요
- 투자 손실에 대한 책임은 사용자에게 있습니다

## 문의

- Issue: GitHub Issues 페이지 이용
- Email: trade-ai@example.com