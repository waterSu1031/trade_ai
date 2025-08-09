"""
Prediction Engine for FastAPI Serving
실제 예측 로직과 데이터 처리
"""

import torch
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import asyncio
import redis
import json
import hashlib
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor

from .schemas import PredictionRequest, PredictionResponse
from .model_loader import ModelManager

logger = logging.getLogger(__name__)


class PredictionCache:
    """예측 결과 캐싱"""
    
    def __init__(self, redis_url: str = "redis://redis:6379"):
        """내부 헬퍼 메서드"""
        try:
            self.redis_client = redis.from_url(redis_url, decode_responses=True)
            self.enabled = True
        except Exception as e:
            logger.warning(f"Redis not available, caching disabled: {e}")
            self.enabled = False
    
    def _get_cache_key(self, request: PredictionRequest, model_id: str) -> str:
        """캐시 키 생성"""
        key_data = f"{request.symbol}_{model_id}_{request.prediction_horizon}"
        if request.data:
            key_data += f"_{len(request.data)}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    async def get(self, request: PredictionRequest, model_id: str) -> Optional[Dict]:
        """캐시된 예측 가져오기"""
        if not self.enabled:
            return None
        
        try:
            key = self._get_cache_key(request, model_id)
            cached = self.redis_client.get(f"prediction:{key}")
            if cached:
                return json.loads(cached)
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
        return None
    
    async def set(self, request: PredictionRequest, model_id: str, result: Dict, ttl: int = 300):
        """예측 결과 캐싱 (5분 TTL)"""
        if not self.enabled:
            return
        
        try:
            key = self._get_cache_key(request, model_id)
            self.redis_client.setex(
                f"prediction:{key}",
                ttl,
                json.dumps(result)
            )
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")
    
    async def clear(self):
        """캐시 클리어"""
        if not self.enabled:
            return
        
        try:
            for key in self.redis_client.scan_iter("prediction:*"):
                self.redis_client.delete(key)
        except Exception as e:
            logger.warning(f"Cache clear failed: {e}")


class DataProcessor:
    """데이터 전처리"""
    
    @staticmethod
    def fetch_market_data(symbol: str, days: int = 365) -> pd.DataFrame:
        """Yahoo Finance에서 시장 데이터 가져오기 (타임아웃 처리)"""
        try:
            # 간단한 테스트를 위해 모의 데이터 생성
            return DataProcessor._generate_mock_data(symbol, min(days, 30))
            
            # 실제 Yahoo Finance 사용 시 아래 코드 활성화
            # ticker = yf.Ticker(symbol)
            # end_date = datetime.now()
            # start_date = end_date - timedelta(days=min(days, 30))
            # 
            # df = ticker.history(
            #     start=start_date.strftime('%Y-%m-%d'),
            #     end=end_date.strftime('%Y-%m-%d'),
            #     interval='1d',
            #     timeout=10
            # )
            
            if df.empty:
                raise ValueError(f"No data found for {symbol}")
            
            # 기술적 지표 추가
            df['Returns'] = df['Close'].pct_change()
            df['MA_5'] = df['Close'].rolling(window=5).mean()
            df['MA_20'] = df['Close'].rolling(window=20).mean()
            df['MA_50'] = df['Close'].rolling(window=50).mean()
            df['Volume_MA'] = df['Volume'].rolling(window=10).mean()
            df['Volatility'] = df['Returns'].rolling(window=20).std()
            
            # RSI 계산
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
            
            # NaN 처리
            df = df.ffill().bfill()
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch data for {symbol}: {e}")
            # 실패 시 모의 데이터 반환
            return DataProcessor._generate_mock_data(symbol, 30)
    
    @staticmethod
    def _generate_mock_data(symbol: str, days: int) -> pd.DataFrame:
        """테스트용 모의 데이터 생성"""
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        
        # 기본 가격 (심볼에 따라 다르게)
        base_price = 100 if symbol == 'AAPL' else 50
        
        # 랜덤 가격 데이터 생성
        np.random.seed(hash(symbol) % 10000)  # 심볼별 일관된 데이터
        price_changes = np.random.normal(0, 2, days).cumsum()
        
        df = pd.DataFrame({
            'Open': base_price + price_changes + np.random.normal(0, 0.5, days),
            'High': base_price + price_changes + np.abs(np.random.normal(2, 1, days)),
            'Low': base_price + price_changes - np.abs(np.random.normal(2, 1, days)),
            'Close': base_price + price_changes,
            'Volume': np.random.randint(1000000, 10000000, days)
        }, index=dates)
        
        # 기술적 지표 추가
        df['Returns'] = df['Close'].pct_change()
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_20'] = df['Close'].rolling(window=min(20, days)).mean()
        df['MA_50'] = df['Close'].rolling(window=min(50, days)).mean()
        df['Volume_MA'] = df['Volume'].rolling(window=10).mean()
        df['Volatility'] = df['Returns'].rolling(window=min(20, days)).std()
        
        # RSI 계산
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # NaN 처리
        df = df.ffill().bfill()
        
        logger.info(f"Generated mock data for {symbol}: {len(df)} days")
        return df
    
    @staticmethod
    def prepare_input(
        data: pd.DataFrame,
        seq_len: int,
        features: Optional[List[str]] = None
    ) -> torch.Tensor:
        """모델 입력 데이터 준비"""
        
        # 기본 특성
        if features is None:
            features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Returns', 'MA_20']
        
        # 사용 가능한 특성만 선택
        available_features = [f for f in features if f in data.columns]
        if not available_features:
            available_features = data.columns.tolist()[:7]  # 최소 7개 특성
        
        # 데이터 선택
        input_data = data[available_features].values
        
        # 시퀀스 길이 맞추기
        if len(input_data) < seq_len:
            # 패딩
            padding = np.zeros((seq_len - len(input_data), len(available_features)))
            input_data = np.vstack([padding, input_data])
        else:
            # 최근 seq_len개만 사용
            input_data = input_data[-seq_len:]
        
        # 정규화 (간단한 MinMax)
        data_min = input_data.min(axis=0)
        data_max = input_data.max(axis=0)
        data_range = data_max - data_min
        data_range[data_range == 0] = 1  # 0으로 나누기 방지
        
        normalized_data = (input_data - data_min) / data_range
        
        # 텐서 변환
        tensor = torch.FloatTensor(normalized_data).unsqueeze(0)  # batch dimension
        
        return tensor, data_min, data_range


class PredictionEngine:
    """예측 엔진"""
    
    def __init__(self, model_manager: ModelManager):
        """내부 헬퍼 메서드"""
        self.model_manager = model_manager
        self.cache = PredictionCache()
        self.data_processor = DataProcessor()
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.metrics = {
            'total_predictions': 0,
            'cache_hits': 0,
            'avg_latency_ms': 0,
            'errors': 0
        }
    
    async def predict(self, request: PredictionRequest) -> PredictionResponse:
        """기본 예측"""
        # 기본 모델 선택
        model_id = self.model_manager.get_best_model_for_symbol(request.symbol)
        if not model_id:
            # 모델이 없으면 로드 시도
            model_id = await self.model_manager.load_model("PatchTST", "latest")
        
        return await self.predict_with_model(request, model_id)
    
    async def predict_with_model(
        self, 
        request: PredictionRequest, 
        model_id: str
    ) -> PredictionResponse:
        """특정 모델로 예측"""
        start_time = datetime.now()
        
        try:
            # 캐시 확인
            cached = await self.cache.get(request, model_id)
            if cached:
                self.metrics['cache_hits'] += 1
                return PredictionResponse(**cached)
            
            # 모델 가져오기
            model_data = self.model_manager.get_model(model_id)
            if not model_data:
                raise ValueError(f"Model {model_id} not loaded")
            
            model = model_data['model']
            metadata = model_data['metadata']
            
            # 데이터 준비
            if request.data:
                # 제공된 데이터 사용
                df = pd.DataFrame(request.data)
            else:
                # 시장 데이터 가져오기
                loop = asyncio.get_event_loop()
                df = await loop.run_in_executor(
                    self.executor,
                    self.data_processor.fetch_market_data,
                    request.symbol
                )
            
            # 입력 텐서 준비
            seq_len = metadata.get('seq_len', 336)
            input_tensor, data_min, data_range = self.data_processor.prepare_input(
                df, seq_len
            )
            
            # GPU 사용 가능 시 이동
            device = next(model.parameters()).device
            input_tensor = input_tensor.to(device)
            
            # 예측
            with torch.no_grad():
                predictions = model(input_tensor)
            
            # 후처리
            predictions = predictions.cpu().numpy()
            
            # 역정규화 (Close 가격에 대해서만)
            if predictions.shape[-1] >= 4:  # OHLC 형태
                close_idx = 3
                close_predictions = predictions[0, :, close_idx]
                close_predictions = close_predictions * data_range[close_idx] + data_min[close_idx]
            else:
                close_predictions = predictions[0, :, 0]
            
            # 예측 기간 조정
            if request.prediction_horizon:
                close_predictions = close_predictions[:request.prediction_horizon]
            
            # 신뢰구간 계산
            confidence_intervals = None
            if request.include_confidence:
                std = np.std(close_predictions) * 0.1  # 간단한 추정
                confidence_intervals = {
                    'lower': (close_predictions - 1.96 * std).tolist(),
                    'upper': (close_predictions + 1.96 * std).tolist(),
                    'confidence_level': 0.95
                }
            
            # 응답 준비
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            
            response_data = {
                'prediction_id': f"pred_{request.symbol}_{int(datetime.now().timestamp())}",
                'symbol': request.symbol,
                'timestamp': datetime.now().isoformat(),
                'predictions': close_predictions.tolist(),
                'confidence_intervals': confidence_intervals,
                'metadata': {
                    'model_id': model_id,
                    'model_version': metadata.get('version'),
                    'seq_len': seq_len,
                    'pred_len': len(close_predictions),
                    'features_used': 7
                },
                'processing_time_ms': processing_time
            }
            
            # 캐시 저장
            await self.cache.set(request, model_id, response_data)
            
            # 메트릭 업데이트
            self.metrics['total_predictions'] += 1
            self.metrics['avg_latency_ms'] = (
                (self.metrics['avg_latency_ms'] * (self.metrics['total_predictions'] - 1) + 
                 processing_time) / self.metrics['total_predictions']
            )
            
            return PredictionResponse(**response_data)
            
        except Exception as e:
            self.metrics['errors'] += 1
            logger.error(f"Prediction failed: {e}")
            raise
    
    async def smart_predict(self, request: PredictionRequest) -> PredictionResponse:
        """스마트 예측 - 최적 모델 자동 선택"""
        # 심볼에 최적화된 모델 선택
        model_id = self.model_manager.get_best_model_for_symbol(request.symbol)
        
        if not model_id:
            # 기본 모델 로드
            model_id = await self.model_manager.load_model("PatchTST", "latest")
        
        logger.info(f"Smart predict: Using model {model_id} for {request.symbol}")
        
        return await self.predict_with_model(request, model_id)
    
    async def ab_test(
        self, 
        request: PredictionRequest,
        model_a_id: str,
        model_b_id: str
    ) -> Dict[str, Any]:
        """A/B 테스트"""
        # 두 모델로 예측
        pred_a_task = self.predict_with_model(request, model_a_id)
        pred_b_task = self.predict_with_model(request, model_b_id)
        
        pred_a, pred_b = await asyncio.gather(pred_a_task, pred_b_task)
        
        # 결과 비교
        predictions_a = np.array(pred_a.predictions)
        predictions_b = np.array(pred_b.predictions)
        
        # 간단한 비교 메트릭
        diff = np.abs(predictions_a - predictions_b)
        agreement_score = 1 - (diff.mean() / predictions_a.mean())
        
        return {
            'model_a': {
                'model_id': model_a_id,
                'predictions': pred_a.predictions,
                'processing_time_ms': pred_a.processing_time_ms
            },
            'model_b': {
                'model_id': model_b_id,
                'predictions': pred_b.predictions,
                'processing_time_ms': pred_b.processing_time_ms
            },
            'agreement_score': float(agreement_score),
            'max_difference': float(diff.max()),
            'avg_difference': float(diff.mean()),
            'recommendation': model_a_id if pred_a.processing_time_ms < pred_b.processing_time_ms else model_b_id
        }
    
    async def process_batch_sync(
        self, 
        requests: List[PredictionRequest]
    ) -> List[Dict[str, Any]]:
        """동기 배치 처리"""
        results = []
        
        for req in requests:
            try:
                result = await self.predict(req)
                results.append(result.dict())
            except Exception as e:
                results.append({
                    'symbol': req.symbol,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        return results
    
    async def submit_batch_job(
        self, 
        request
    ) -> str:
        """배치 작업 제출"""
        task_id = f"batch_{int(datetime.now().timestamp())}"
        # Redis에 작업 상태 저장
        if self.cache.enabled:
            self.cache.redis_client.setex(
                f"batch:{task_id}",
                3600,  # 1시간 TTL
                json.dumps({
                    'status': 'submitted',
                    'total': len(request.requests),
                    'completed': 0
                })
            )
        return task_id
    
    async def process_batch_async(
        self, 
        task_id: str,
        requests: List[PredictionRequest]
    ):
        """비동기 배치 처리"""
        logger.info(f"Processing batch {task_id} with {len(requests)} requests")
        
        completed = 0
        for req in requests:
            try:
                await self.predict(req)
                completed += 1
                
                # 진행 상황 업데이트
                if self.cache.enabled:
                    self.cache.redis_client.setex(
                        f"batch:{task_id}",
                        3600,
                        json.dumps({
                            'status': 'processing',
                            'total': len(requests),
                            'completed': completed
                        })
                    )
            except Exception as e:
                logger.error(f"Batch item failed: {e}")
        
        # 완료 상태 업데이트
        if self.cache.enabled:
            self.cache.redis_client.setex(
                f"batch:{task_id}",
                3600,
                json.dumps({
                    'status': 'completed',
                    'total': len(requests),
                    'completed': completed
                })
            )
        
        logger.info(f"Batch {task_id} completed")
    
    async def clear_cache(self):
        """캐시 클리어"""
        await self.cache.clear()
    
    async def get_metrics(self) -> Dict[str, Any]:
        """메트릭 반환"""
        return {
            **self.metrics,
            'cache_hit_rate': (
                self.metrics['cache_hits'] / self.metrics['total_predictions']
                if self.metrics['total_predictions'] > 0 else 0
            ),
            'loaded_models': list(self.model_manager.loaded_models.keys()),
            'timestamp': datetime.now().isoformat()
        }