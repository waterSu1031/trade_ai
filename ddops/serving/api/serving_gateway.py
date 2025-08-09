"""
FastAPI Gateway for Model Serving
모델 서빙을 위한 API 게이트웨이
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
from datetime import datetime, timedelta
import httpx
import logging
import json
import asyncio
import numpy as np
import pandas as pd
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
import os

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Trading DD Model Serving API",
    description="AI 기반 트레이딩 모델 서빙 API",
    version="1.0.0"
)

# CORS 미들웨어
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 보안 설정
security = HTTPBearer()

# 설정
MODEL_SERVING_URL = os.getenv("MODEL_SERVING_URL", "http://model-serving:8000")
DDFLOW_URL = os.getenv("DDFLOW_URL", "http://mlflow:5000")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379")


# Pydantic 모델
class PredictionRequest(BaseModel):
    """예측 요청 데이터 모델"""
    symbol: str = Field(..., description="주식 심볼 (예: AAPL)")
    data: Optional[List[Dict[str, Any]]] = Field(None, description="직접 제공된 시계열 데이터")
    timerange: Optional[Dict[str, str]] = Field(None, description="데이터 시간 범위")
    model_version: Optional[str] = Field("latest", description="모델 버전")
    prediction_horizon: Optional[int] = Field(96, description="예측 기간")
    include_confidence: bool = Field(True, description="신뢰구간 포함 여부")


class BatchPredictionRequest(BaseModel):
    """BatchPredictionRequest 클래스"""
    requests: List[PredictionRequest] = Field(..., description="배치 예측 요청들")
    async_processing: bool = Field(False, description="비동기 처리 여부")


class PredictionResponse(BaseModel):
    """예측 응답 데이터 모델"""
    prediction_id: str
    symbol: str
    timestamp: str
    predictions: List[float]
    confidence_intervals: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any]
    processing_time_ms: float


class ModelInfo(BaseModel):
    """ModelInfo 클래스"""
    name: str
    version: str
    status: str
    framework: str
    created_at: str
    metrics: Dict[str, float]


class HealthResponse(BaseModel):
    """HealthResponse 클래스"""
    status: str
    timestamp: str
    services: Dict[str, str]
    model_status: Dict[str, str]


# 의존성
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """사용자 인증 (간단한 버전)"""
    # 실제로는 JWT 토큰 검증 등을 구현
    if credentials.credentials != "demo-token":
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    return {"user_id": "demo_user", "permissions": ["read", "write"]}


# 헬스체크
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """서비스 상태 확인"""
    services = {}
    model_status = {}
    
    try:
        # Model Serving 상태 확인
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(f"{MODEL_SERVING_URL}/health", timeout=5.0)
                if response.status_code == 200:
                    serving_health = response.json()
                    services["model_serving"] = serving_health.get("status", "unhealthy")
                else:
                    services["model_serving"] = "unhealthy"
            except:
                services["model_serving"] = "unreachable"
            
            # DDflow 상태 확인
            try:
                response = await client.get(f"{DDFLOW_URL}/health", timeout=5.0)
                services["ddflow"] = "healthy" if response.status_code == 200 else "unhealthy"
            except:
                services["ddflow"] = "unreachable"
            
            # 모델 상태 확인
            try:
                response = await client.get(f"{MODEL_SERVING_URL}/models", timeout=5.0)
                if response.status_code == 200:
                    models = response.json()
                    for model in models:
                        model_status[model.get("name", "unknown")] = model.get("version", "unknown")
            except:
                model_status["error"] = "unable_to_fetch"
    
    except Exception as e:
        logger.error(f"Health check failed: {e}")
    
    overall_status = "healthy" if all(
        status == "healthy" for status in services.values()
    ) else "degraded"
    
    return HealthResponse(
        status=overall_status,
        timestamp=datetime.now().isoformat(),
        services=services,
        model_status=model_status
    )


# 모델 정보
@app.get("/models", response_model=List[ModelInfo])
async def list_models(user: dict = Depends(get_current_user)):
    """사용 가능한 모델 목록"""
    try:
        # DDflow에서 모델 정보 가져오기
        mlflow.set_tracking_uri(DDFLOW_URL)
        client = MlflowClient()
        
        models = []
        
        try:
            registered_models = client.search_registered_models()
            
            for rm in registered_models:
                latest_version = client.get_latest_versions(
                    rm.name, stages=["Production", "Staging"]
                )
                
                if latest_version:
                    version = latest_version[0]
                    run = client.get_run(version.run_id)
                    
                    models.append(ModelInfo(
                        name=rm.name,
                        version=version.version,
                        status=version.current_stage,
                        framework="PyTorch",
                        created_at=version.creation_timestamp,
                        metrics=run.data.metrics
                    ))
        
        except Exception as e:
            logger.warning(f"Could not fetch DDflow models: {e}")
        
        # Model Serving에서 배포된 모델 정보
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(f"{MODEL_SERVING_URL}/models")
                if response.status_code == 200:
                    serving_models = response.json()
                    
                    for model in serving_models:
                        if not any(m['name'] == model['name'] for m in models):
                            models.append(ModelInfo(
                                name=model.get("name", "Unknown"),
                                version=model.get("version", "Unknown"),
                                status=model.get("stage", "deployed"),
                                framework="FastAPI",
                                created_at=model.get("created_at", datetime.now().isoformat()),
                                metrics=model.get("metrics", {})
                            ))
            except Exception as e:
                logger.warning(f"Could not fetch serving models: {e}")
        
        return models
        
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve model information")


# 단일 예측
@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    user: dict = Depends(get_current_user)
):
    """단일 심볼 예측"""
    start_time = datetime.now()
    
    try:
        # 요청 데이터 준비
        payload = {
            "data": {
                "symbol": request.symbol,
                "data": request.data,
                "timerange": request.timerange or {
                    "start": (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"),
                    "end": datetime.now().strftime("%Y-%m-%d"),
                    "interval": "1d"
                }
            }
        }
        
        # Model Serving에 예측 요청
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{MODEL_SERVING_URL}/predict",
                json=request.dict(),
                timeout=30.0
            )
            
            if response.status_code != 200:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Model prediction failed: {response.text}"
                )
            
            result = response.json()
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # 응답 포맷
        return PredictionResponse(
            prediction_id=result.get("prediction_id", f"pred_{int(datetime.now().timestamp())}"),
            symbol=request.symbol,
            timestamp=datetime.now().isoformat(),
            predictions=result.get("predictions", []),
            confidence_intervals=result.get("confidence_intervals") if request.include_confidence else None,
            metadata=result.get("metadata", {}),
            processing_time_ms=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# 배치 예측
@app.post("/predict/batch")
async def batch_predict(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user)
):
    """배치 예측"""
    
    if request.async_processing:
        # 비동기 처리
        task_id = f"batch_{int(datetime.now().timestamp())}"
        background_tasks.add_task(process_batch_async, task_id, request.requests)
        
        return {
            "task_id": task_id,
            "status": "processing",
            "estimated_time": len(request.requests) * 2,  # 요청당 2초 추정
            "total_requests": len(request.requests)
        }
    
    else:
        # 동기 처리
        results = []
        
        for req in request.requests:
            try:
                result = await predict(req, user)
                results.append(result)
            except Exception as e:
                results.append({
                    "symbol": req.symbol,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
        
        return {
            "results": results,
            "total_processed": len(results),
            "timestamp": datetime.now().isoformat()
        }


# 비동기 배치 처리
async def process_batch_async(task_id: str, requests: List[PredictionRequest]):
    """비동기 배치 처리 작업"""
    logger.info(f"Starting batch processing task: {task_id}")
    
    # 실제로는 Redis나 데이터베이스에 결과 저장
    results = []
    
    for req in requests:
        try:
            # 단순화된 처리 (실제로는 predict 함수 호출)
            result = {
                "symbol": req.symbol,
                "status": "completed",
                "timestamp": datetime.now().isoformat()
            }
            results.append(result)
            await asyncio.sleep(1)  # 시뮬레이션
            
        except Exception as e:
            results.append({
                "symbol": req.symbol,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
    
    logger.info(f"Completed batch processing task: {task_id}")
    # 결과를 저장소에 저장 (Redis 등)


# 배치 작업 상태 확인
@app.get("/predict/batch/{task_id}")
async def get_batch_status(task_id: str, user: dict = Depends(get_current_user)):
    """배치 작업 상태 확인"""
    # 실제로는 Redis나 데이터베이스에서 상태 확인
    return {
        "task_id": task_id,
        "status": "completed",  # processing, completed, failed
        "progress": 100,
        "results_available": True
    }


# 모델 재배포
@app.post("/models/{model_name}/deploy")
async def deploy_model(
    model_name: str,
    version: Optional[str] = "latest",
    user: dict = Depends(get_current_user)
):
    """DDflow에서 모델을 FastAPI로 배포"""
    try:
        # DDflow에서 모델 가져오기
        mlflow.set_tracking_uri(DDFLOW_URL)
        client = MlflowClient()
        
        if version == "latest":
            versions = client.get_latest_versions(model_name, stages=["Production"])
            if not versions:
                versions = client.get_latest_versions(model_name, stages=["Staging"])
            if not versions:
                raise HTTPException(status_code=404, detail="No model version found")
            model_version = versions[0].version
        else:
            model_version = version
        
        # 배포 스크립트 실행 (백그라운드)
        return {
            "status": "deployment_started",
            "model_name": model_name,
            "version": model_version,
            "estimated_time": "5-10 minutes"
        }
        
    except Exception as e:
        logger.error(f"Model deployment failed: {e}")
        raise HTTPException(status_code=500, detail=f"Deployment failed: {str(e)}")


# 메트릭스 엔드포인트
@app.get("/metrics")
async def get_metrics():
    """서빙 메트릭스"""
    try:
        # Model Serving 메트릭스
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{MODEL_SERVING_URL}/metrics")
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": "Could not fetch metrics"}
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)