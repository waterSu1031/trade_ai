"""
Pydantic Schemas for FastAPI Serving
API 요청/응답 모델 정의
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime


class PredictionRequest(BaseModel):
    """예측 요청"""
    symbol: str = Field(..., description="주식 심볼 (예: AAPL, GOOGL)")
    data: Optional[List[Dict[str, Any]]] = Field(
        None, 
        description="직접 제공된 시계열 데이터 (제공하지 않으면 Yahoo Finance에서 자동 수집)"
    )
    model_version: Optional[str] = Field(
        "latest", 
        description="사용할 모델 버전 (latest, production, staging, v1, v2 등)"
    )
    prediction_horizon: Optional[int] = Field(
        96, 
        description="예측 기간 (타임스텝 수)",
        ge=1,
        le=192
    )
    include_confidence: bool = Field(
        True, 
        description="신뢰구간 포함 여부"
    )
    features: Optional[List[str]] = Field(
        None,
        description="사용할 특성 목록 (기본값: ['Open', 'High', 'Low', 'Close', 'Volume', 'Returns', 'MA_20'])"
    )
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "symbol": "AAPL",
                "model_version": "production",
                "prediction_horizon": 96,
                "include_confidence": True
            }
        }


class BatchPredictionRequest(BaseModel):
    """배치 예측 요청"""
    requests: List[PredictionRequest] = Field(
        ..., 
        description="배치로 처리할 예측 요청 목록"
    )
    async_processing: bool = Field(
        False, 
        description="비동기 처리 여부 (True면 즉시 task_id 반환)"
    )
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "requests": [
                    {"symbol": "AAPL", "prediction_horizon": 96},
                    {"symbol": "GOOGL", "prediction_horizon": 48},
                    {"symbol": "MSFT", "prediction_horizon": 24}
                ],
                "async_processing": False
            }
        }


class PredictionResponse(BaseModel):
    """예측 응답"""
    prediction_id: str = Field(..., description="고유 예측 ID")
    symbol: str = Field(..., description="예측 대상 심볼")
    timestamp: str = Field(..., description="예측 생성 시간")
    predictions: List[float] = Field(..., description="예측 값 목록")
    confidence_intervals: Optional[Dict[str, Any]] = Field(
        None, 
        description="신뢰구간 (lower, upper, confidence_level)"
    )
    metadata: Dict[str, Any] = Field(
        ..., 
        description="예측 메타데이터 (모델 정보, 파라미터 등)"
    )
    processing_time_ms: float = Field(..., description="처리 시간 (밀리초)")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "prediction_id": "pred_AAPL_1234567890",
                "symbol": "AAPL",
                "timestamp": "2024-01-01T12:00:00",
                "predictions": [150.5, 151.2, 152.1],
                "confidence_intervals": {
                    "lower": [149.0, 149.5, 150.0],
                    "upper": [152.0, 153.0, 154.0],
                    "confidence_level": 0.95
                },
                "metadata": {
                    "model_id": "PatchTST_Production",
                    "model_version": "v3",
                    "seq_len": 336,
                    "pred_len": 96
                },
                "processing_time_ms": 125.5
            }
        }


class ModelInfo(BaseModel):
    """모델 정보"""
    name: str = Field(..., description="모델 이름")
    version: str = Field(..., description="모델 버전")
    stage: str = Field(..., description="모델 스테이지 (Production, Staging, None, Loaded)")
    created_at: str = Field(..., description="생성 시간")
    model_id: str = Field(..., description="고유 모델 ID")
    status: Optional[str] = Field(None, description="모델 상태")
    run_id: Optional[str] = Field(None, description="MLflow 실행 ID")
    in_memory: Optional[bool] = Field(False, description="메모리 로드 여부")
    metrics: Optional[Dict[str, float]] = Field(None, description="모델 메트릭")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "name": "PatchTST_Tech",
                "version": "v3",
                "stage": "Production",
                "created_at": "2024-01-01T10:00:00",
                "model_id": "PatchTST_Tech_v3",
                "status": "READY",
                "run_id": "abc123def456",
                "in_memory": True,
                "metrics": {
                    "mse": 0.0123,
                    "mae": 0.0987
                }
            }
        }


class HealthResponse(BaseModel):
    """헬스체크 응답"""
    status: str = Field(..., description="서비스 상태 (healthy, degraded, unhealthy, starting)")
    models_loaded: int = Field(..., description="로드된 모델 수")
    available_models: List[str] = Field(..., description="사용 가능한 모델 ID 목록")
    mlflow_connected: bool = Field(..., description="MLflow 연결 상태")
    error: Optional[str] = Field(None, description="에러 메시지")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "models_loaded": 3,
                "available_models": [
                    "PatchTST_Production",
                    "PatchTST_Tech_v3",
                    "PatchTST_latest"
                ],
                "mlflow_connected": True
            }
        }


class ABTestRequest(BaseModel):
    """A/B 테스트 요청"""
    request: PredictionRequest = Field(..., description="예측 요청")
    model_a: str = Field("production", description="첫 번째 모델 ID 또는 스테이지")
    model_b: str = Field("staging", description="두 번째 모델 ID 또는 스테이지")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "request": {
                    "symbol": "AAPL",
                    "prediction_horizon": 48
                },
                "model_a": "production",
                "model_b": "staging"
            }
        }


class ABTestResponse(BaseModel):
    """A/B 테스트 응답"""
    model_a: Dict[str, Any] = Field(..., description="모델 A 결과")
    model_b: Dict[str, Any] = Field(..., description="모델 B 결과")
    agreement_score: float = Field(..., description="두 모델의 일치도 (0-1)")
    max_difference: float = Field(..., description="최대 예측 차이")
    avg_difference: float = Field(..., description="평균 예측 차이")
    recommendation: str = Field(..., description="추천 모델 ID")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "model_a": {
                    "model_id": "PatchTST_Production",
                    "predictions": [150.5, 151.2],
                    "processing_time_ms": 120.5
                },
                "model_b": {
                    "model_id": "PatchTST_Staging",
                    "predictions": [149.8, 150.9],
                    "processing_time_ms": 135.2
                },
                "agreement_score": 0.95,
                "max_difference": 0.7,
                "avg_difference": 0.5,
                "recommendation": "PatchTST_Production"
            }
        }


class BatchJobStatus(BaseModel):
    """배치 작업 상태"""
    task_id: str = Field(..., description="작업 ID")
    status: str = Field(..., description="작업 상태 (submitted, processing, completed, failed)")
    total_requests: int = Field(..., description="전체 요청 수")
    completed_requests: int = Field(..., description="완료된 요청 수")
    estimated_time_remaining: Optional[int] = Field(None, description="예상 남은 시간 (초)")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "task_id": "batch_1234567890",
                "status": "processing",
                "total_requests": 100,
                "completed_requests": 45,
                "estimated_time_remaining": 110
            }
        }


class MetricsResponse(BaseModel):
    """메트릭 응답"""
    total_predictions: int = Field(..., description="총 예측 수")
    cache_hits: int = Field(..., description="캐시 히트 수")
    cache_hit_rate: float = Field(..., description="캐시 히트율")
    avg_latency_ms: float = Field(..., description="평균 지연 시간 (밀리초)")
    errors: int = Field(..., description="에러 발생 수")
    loaded_models: List[str] = Field(..., description="로드된 모델 목록")
    timestamp: str = Field(..., description="메트릭 수집 시간")
    
    class Config:
        """Config 클래스"""
        json_schema_extra = {
            "example": {
                "total_predictions": 1000,
                "cache_hits": 250,
                "cache_hit_rate": 0.25,
                "avg_latency_ms": 145.7,
                "errors": 5,
                "loaded_models": ["PatchTST_Production", "PatchTST_Tech_v3"],
                "timestamp": "2024-01-01T12:00:00"
            }
        }