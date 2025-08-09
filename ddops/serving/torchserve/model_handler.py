"""
TorchServe Model Handler for PatchTST
시계열 예측 모델 서빙용 핸들러
"""

import json
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime
import mlflow
from mlflow.tracking import MlflowClient

from ts.torch_handler.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class PatchTSTHandler(BaseHandler):
    """
    PatchTST 모델용 TorchServe 핸들러
    """
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        super().__init__()
        self.model = None
        self.device = None
        self.initialized = False
        self.seq_len = 336
        self.pred_len = 96
        self.feature_columns = None
        self.scaler = None
        
    def initialize(self, context):
        """모델 초기화"""
        logger.info("Initializing PatchTST handler...")
        
        # 컨텍스트에서 설정 가져오기
        self.manifest = context.manifest
        properties = context.system_properties
        model_dir = properties.get("model_dir")
        
        # 디바이스 설정
        self.device = torch.device(
            "cuda:" + str(properties.get("gpu_id")) if torch.cuda.is_available() else "cpu"
        )
        
        # 모델 로드
        model_file = Path(model_dir) / "model.pth"
        if model_file.exists():
            self.model = torch.jit.load(model_file, map_location=self.device)
        else:
            # MLflow에서 모델 로드
            self._load_from_mlflow(model_dir)
        
        # 설정 파일 로드
        config_file = Path(model_dir) / "config.json"
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
                self.seq_len = config.get('seq_len', 336)
                self.pred_len = config.get('pred_len', 96)
                self.feature_columns = config.get('feature_columns', [])
        
        # 스케일러 로드
        scaler_file = Path(model_dir) / "scaler.pkl"
        if scaler_file.exists():
            import pickle
            with open(scaler_file, 'rb') as f:
                self.scaler = pickle.load(f)
        
        self.model.eval()
        self.initialized = True
        logger.info("PatchTST handler initialized successfully")
    
    def _load_from_mlflow(self, model_dir: str):
        """MLflow에서 최신 모델 로드"""
        try:
            # MLflow 클라이언트 설정
            mlflow.set_tracking_uri("http://mlflow:5000")
            client = MlflowClient()
            
            # 최신 모델 버전 가져오기
            model_name = "PatchTST_Production"
            latest_version = client.get_latest_versions(
                model_name, stages=["Production"]
            )
            
            if not latest_version:
                latest_version = client.get_latest_versions(
                    model_name, stages=["Staging"]
                )
            
            if latest_version:
                model_uri = f"models:/{model_name}/{latest_version[0].version}"
                self.model = mlflow.pytorch.load_model(model_uri, map_location=self.device)
                logger.info(f"Loaded model from MLflow: {model_uri}")
            else:
                raise ValueError(f"No model found in MLflow registry: {model_name}")
                
        except Exception as e:
            logger.error(f"Failed to load model from MLflow: {e}")
            raise
    
    def preprocess(self, data: List[Dict[str, Any]]) -> torch.Tensor:
        """입력 데이터 전처리"""
        try:
            # JSON 데이터를 DataFrame으로 변환
            if isinstance(data[0], str):
                # JSON 문자열인 경우
                parsed_data = [json.loads(item) for item in data]
            else:
                parsed_data = data
            
            batch_tensors = []
            
            for item in parsed_data:
                if 'data' in item:
                    # 시계열 데이터
                    df = pd.DataFrame(item['data'])
                elif 'symbol' in item and 'timerange' in item:
                    # 심볼과 시간 범위로 데이터 요청
                    df = self._fetch_symbol_data(item['symbol'], item['timerange'])
                else:
                    # 직접 DataFrame 형태
                    df = pd.DataFrame(item)
                
                # 특성 선택 및 정렬
                if self.feature_columns:
                    df = df[self.feature_columns]
                
                # 스케일링
                if self.scaler:
                    scaled_data = self.scaler.transform(df.values)
                else:
                    scaled_data = df.values
                
                # 시퀀스 길이 맞추기
                if len(scaled_data) < self.seq_len:
                    # 패딩
                    padding = np.zeros((self.seq_len - len(scaled_data), scaled_data.shape[1]))
                    scaled_data = np.vstack([padding, scaled_data])
                elif len(scaled_data) > self.seq_len:
                    # 마지막 seq_len개만 사용
                    scaled_data = scaled_data[-self.seq_len:]
                
                # 텐서로 변환
                tensor = torch.FloatTensor(scaled_data).unsqueeze(0)  # batch dimension 추가
                batch_tensors.append(tensor)
            
            # 배치로 결합
            batch_tensor = torch.cat(batch_tensors, dim=0)
            return batch_tensor.to(self.device)
            
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise
    
    def _fetch_symbol_data(self, symbol: str, timerange: Dict[str, str]) -> pd.DataFrame:
        """심볼 데이터 가져오기"""
        import yfinance as yf
        
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=timerange.get('start'),
            end=timerange.get('end'),
            interval=timerange.get('interval', '1d')
        )
        
        # 기본 특징들
        if df.empty:
            raise ValueError(f"No data found for {symbol}")
        
        # 기술적 지표 추가 (간단한 버전)
        df['Returns'] = df['Close'].pct_change()
        df['MA_5'] = df['Close'].rolling(5).mean()
        df['MA_20'] = df['Close'].rolling(20).mean()
        df['Volume_MA_10'] = df['Volume'].rolling(10).mean()
        
        # NaN 처리
        df = df.ffill().bfill()
        
        return df
    
    def inference(self, model_input: torch.Tensor) -> torch.Tensor:
        """모델 추론"""
        try:
            with torch.no_grad():
                # 모델 예측
                predictions = self.model(model_input)
                
                # 차원 확인 및 조정
                if len(predictions.shape) == 3:
                    # (batch, seq, features) -> (batch, pred_len, features)
                    if predictions.shape[1] != self.pred_len:
                        predictions = predictions[:, -self.pred_len:, :]
                
            return predictions
            
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise
    
    def postprocess(self, inference_output: torch.Tensor) -> List[Dict[str, Any]]:
        """후처리 및 결과 포맷"""
        try:
            predictions = inference_output.cpu().numpy()
            results = []
            
            for i, pred in enumerate(predictions):
                # 스케일링 역변환
                if self.scaler and hasattr(self.scaler, 'inverse_transform'):
                    try:
                        pred_rescaled = self.scaler.inverse_transform(pred)
                    except:
                        pred_rescaled = pred
                else:
                    pred_rescaled = pred
                
                # 결과 포맷
                result = {
                    'prediction_id': f"pred_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i}",
                    'timestamp': datetime.now().isoformat(),
                    'predictions': pred_rescaled.tolist(),
                    'prediction_horizon': self.pred_len,
                    'confidence_intervals': self._calculate_confidence_intervals(pred_rescaled),
                    'metadata': {
                        'model_type': 'PatchTST',
                        'sequence_length': self.seq_len,
                        'prediction_length': self.pred_len,
                        'features': self.feature_columns or []
                    }
                }
                
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Postprocessing failed: {e}")
            raise
    
    def _calculate_confidence_intervals(self, predictions: np.ndarray, confidence: float = 0.95) -> Dict[str, List]:
        """신뢰구간 계산 (간단한 버전)"""
        try:
            # 간단한 통계적 신뢰구간
            std = np.std(predictions, axis=1) if len(predictions.shape) > 1 else np.std(predictions)
            z_score = 1.96  # 95% 신뢰구간
            
            if len(predictions.shape) > 1:
                lower = predictions - z_score * std[:, np.newaxis]
                upper = predictions + z_score * std[:, np.newaxis]
            else:
                lower = predictions - z_score * std
                upper = predictions + z_score * std
            
            return {
                'lower': lower.tolist(),
                'upper': upper.tolist(),
                'confidence_level': confidence
            }
            
        except Exception as e:
            logger.warning(f"Failed to calculate confidence intervals: {e}")
            return {'lower': [], 'upper': [], 'confidence_level': confidence}


def get_model_handler():
    """핸들러 인스턴스 반환"""
    return PatchTSTHandler()