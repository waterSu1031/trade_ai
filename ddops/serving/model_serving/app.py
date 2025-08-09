"""
FastAPI Model Serving Application
PatchTST 모델의 다양한 버전을 동적으로 서빙
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
from typing import Dict, Optional
import os

from .model_loader import ModelManager
from .predictor import PredictionEngine
from .schemas import (
    PredictionRequest, 
    BatchPredictionRequest,
    PredictionResponse,
    ModelInfo,
    HealthResponse
)

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 전역 모델 매니저
model_manager = None
prediction_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """애플리케이션 생명주기 관리"""
    global model_manager, prediction_engine
    
    # 시작 시
    logger.info("Initializing model serving application...")
    model_manager = ModelManager(
        mlflow_uri=os.getenv("DDFLOW_TRACKING_URI", "http://mlflow:5000"),
        cache_dir="/app/model_cache"
    )
    prediction_engine = PredictionEngine(model_manager)
    
    # 기본 모델 로드
    try:
        await model_manager.load_default_models()
        logger.info("Default models loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load default models: {e}")
    
    yield
    
    # 종료 시
    logger.info("Shutting down model serving application...")
    if model_manager:
        await model_manager.cleanup()


app = FastAPI(
    title="PatchTST Model Serving API",
    description="동적 PatchTST 모델 서빙 시스템",
    version="2.0.0",
    lifespan=lifespan
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 헬스체크
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """서비스 상태 확인"""
    try:
        models_loaded = len(model_manager.loaded_models) if model_manager else 0
        
        return HealthResponse(
            status="healthy" if models_loaded > 0 else "starting",
            models_loaded=models_loaded,
            available_models=list(model_manager.loaded_models.keys()) if model_manager else [],
            ddflow_connected=model_manager.check_mlflow_connection() if model_manager else False
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            models_loaded=0,
            available_models=[],
            ddflow_connected=False,
            error=str(e)
        )


# 모델 목록
@app.get("/models", response_model=list[ModelInfo])
async def list_models():
    """사용 가능한 모델 목록"""
    if not model_manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")
    
    return await model_manager.list_available_models()


# 모델 로드
@app.post("/models/load")
async def load_model(
    model_name: str,
    version: Optional[str] = "latest",
    stage: Optional[str] = None
):
    """MLflow에서 모델 로드"""
    if not model_manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")
    
    try:
        model_id = await model_manager.load_model(model_name, version, stage)
        return {
            "status": "success",
            "model_id": model_id,
            "message": f"Model {model_name} loaded successfully"
        }
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 단일 예측 - 기본 모델
@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """기본 모델을 사용한 예측"""
    if not prediction_engine:
        raise HTTPException(status_code=503, detail="Prediction engine not initialized")
    
    try:
        return await prediction_engine.predict(request)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 단일 예측 - 특정 모델 버전
@app.post("/predict/{model_version}", response_model=PredictionResponse)
async def predict_with_version(
    model_version: str,
    request: PredictionRequest
):
    """특정 모델 버전을 사용한 예측"""
    if not prediction_engine:
        raise HTTPException(status_code=503, detail="Prediction engine not initialized")
    
    try:
        return await prediction_engine.predict_with_model(request, model_version)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 스마트 예측 - 심볼별 최적 모델 선택
@app.post("/predict/smart", response_model=PredictionResponse)
async def smart_predict(request: PredictionRequest):
    """심볼과 조건에 따라 최적 모델 자동 선택"""
    if not prediction_engine:
        raise HTTPException(status_code=503, detail="Prediction engine not initialized")
    
    try:
        return await prediction_engine.smart_predict(request)
    except Exception as e:
        logger.error(f"Smart prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 배치 예측
@app.post("/predict/batch")
async def batch_predict(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks
):
    """배치 예측 처리"""
    if not prediction_engine:
        raise HTTPException(status_code=503, detail="Prediction engine not initialized")
    
    try:
        if request.async_processing:
            # 비동기 처리
            task_id = await prediction_engine.submit_batch_job(request)
            background_tasks.add_task(
                prediction_engine.process_batch_async,
                task_id,
                request.requests
            )
            return {
                "task_id": task_id,
                "status": "processing",
                "total_requests": len(request.requests)
            }
        else:
            # 동기 처리
            results = await prediction_engine.process_batch_sync(request.requests)
            return {
                "results": results,
                "total_processed": len(results)
            }
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# A/B 테스트
@app.post("/predict/ab_test")
async def ab_test_predict(
    request: PredictionRequest,
    model_a: str = "production",
    model_b: str = "staging"
):
    """두 모델의 예측 결과 비교"""
    if not prediction_engine:
        raise HTTPException(status_code=503, detail="Prediction engine not initialized")
    
    try:
        return await prediction_engine.ab_test(request, model_a, model_b)
    except Exception as e:
        logger.error(f"A/B test failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 모델 언로드
@app.delete("/models/{model_id}")
async def unload_model(model_id: str):
    """메모리에서 모델 언로드"""
    if not model_manager:
        raise HTTPException(status_code=503, detail="Model manager not initialized")
    
    try:
        await model_manager.unload_model(model_id)
        return {"status": "success", "message": f"Model {model_id} unloaded"}
    except Exception as e:
        logger.error(f"Failed to unload model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 캐시 클리어
@app.post("/cache/clear")
async def clear_cache():
    """예측 캐시 클리어"""
    if not prediction_engine:
        raise HTTPException(status_code=503, detail="Prediction engine not initialized")
    
    await prediction_engine.clear_cache()
    return {"status": "success", "message": "Cache cleared"}


# 메트릭스
@app.get("/metrics")
async def get_metrics():
    """서빙 메트릭스"""
    if not prediction_engine:
        return {"error": "Prediction engine not initialized"}
    
    return await prediction_engine.get_metrics()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)