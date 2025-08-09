import torch
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Tuple
import argparse
from datetime import datetime, timedelta
import json

from .config import TechConfig
from .models.patch_tst import PatchTST, PatchTSTForecaster
from .data.dataset import TechTimeSeriesDataset, StreamingDataset
from ..common.base.predictor import BasePredictor
from ..common.data.loader import UniversalDataLoader
from ..common.data.preprocessor import TimeSeriesPreprocessor
from ..common.utils.logger import get_logger


class TechPredictor(BasePredictor):
    """Tech 모듈 예측기"""
    
    def __init__(self, 
        """내부 헬퍼 메서드"""
                 model: torch.nn.Module,
                 config: Optional[Dict[str, Any]] = None,
                 model_path: Optional[Path] = None):
        super().__init__(model, config, model_path)
        
        # 전처리기 설정
        self.preprocessor = TimeSeriesPreprocessor(config)
        self.feature_names = None
        self.scaler = None
        
        # 예측기 설정
        self.forecaster = PatchTSTForecaster(model, config)
        
    def preprocess(self, data: Union[np.ndarray, pd.DataFrame, Dict]) -> torch.Tensor:
        """입력 데이터 전처리"""
        # DataFrame으로 변환
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, np.ndarray):
            df = pd.DataFrame(data, columns=self.feature_names)
        else:
            df = data.copy()
            
        # 기술 지표 추가
        if self.config.get('use_technical_indicators', True):
            df = self.preprocessor.add_technical_indicators(df)
            
        # 특징 선택
        if self.feature_names is None:
            self.feature_names = self._select_features(df)
            
        features = df[self.feature_names]
        
        # 스케일링
        if self.config.get('scaling', True):
            features = self.preprocessor.transform(features)
            
        # 텐서로 변환
        tensor = torch.FloatTensor(features.values)
        
        # 배치 차원 추가
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
            
        return tensor
        
    def postprocess(self, predictions: torch.Tensor) -> Union[np.ndarray, pd.DataFrame, Dict]:
        """모델 출력 후처리"""
        # CPU로 이동 및 numpy 변환
        predictions = predictions.cpu().numpy()
        
        # 스케일링 역변환
        if self.scaler is not None:
            pred_shape = predictions.shape
            predictions = predictions.reshape(-1, pred_shape[-1])
            predictions = self.scaler.inverse_transform(predictions)
            predictions = predictions.reshape(pred_shape)
            
        # DataFrame으로 변환
        if len(predictions.shape) == 3:
            # [batch, seq, features]
            results = []
            for batch_pred in predictions:
                df = pd.DataFrame(batch_pred, columns=['prediction'])
                results.append(df)
            return results[0] if len(results) == 1 else results
        else:
            return pd.DataFrame(predictions, columns=['prediction'])
            
    def _select_features(self, df: pd.DataFrame) -> List[str]:
        """사용할 특징 선택"""
        # 기본 OHLCV
        features = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # 추가 특징
        for col in df.columns:
            if col not in features and col in self.config.get('features', []):
                features.append(col)
                
        return [f for f in features if f in df.columns]
        
    def predict_future(self, 
                      symbol: str,
                      n_days: int,
                      start_date: Optional[str] = None) -> pd.DataFrame:
        """미래 예측"""
        # 데이터 로드
        loader = UniversalDataLoader()
        
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            
        data = loader.load(
            'yahoo',
            ticker=symbol,
            start_date=start_date,
            interval=self.config.get('interval', '1d')
        )
        
        # 필요한 시퀀스 길이만큼 추출
        seq_len = self.config.get('seq_len', 336)
        if len(data) < seq_len:
            raise ValueError(f"Not enough data. Need {seq_len}, got {len(data)}")
            
        # 최근 데이터 사용
        recent_data = data.iloc[-seq_len:]
        
        # 전처리
        input_tensor = self.preprocess(recent_data)
        
        # 다단계 예측
        predictions = self.forecaster.multi_step_forecast(input_tensor, n_days)
        
        # 후처리
        result = self.postprocess(predictions)
        
        # 날짜 인덱스 생성
        last_date = data.index[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=n_days,
            freq='D'
        )
        
        result.index = future_dates
        
        return result
        
    def predict_with_confidence(self,
                              data: pd.DataFrame,
                              confidence_level: float = 0.95) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """신뢰 구간과 함께 예측"""
        # 전처리
        input_tensor = self.preprocess(data)
        
        # MC Dropout을 통한 불확실성 추정
        mean_pred, std_pred = self.forecaster.forecast_with_uncertainty(
            input_tensor,
            n_samples=100
        )
        
        # 후처리
        mean_result = self.postprocess(mean_pred)
        std_result = self.postprocess(std_pred)
        
        # 신뢰 구간 계산
        z_score = 1.96  # 95% 신뢰 구간
        lower_bound = mean_result - z_score * std_result
        upper_bound = mean_result + z_score * std_result
        
        # 결과 정리
        predictions = pd.DataFrame({
            'mean': mean_result.values.flatten(),
            'lower': lower_bound.values.flatten(),
            'upper': upper_bound.values.flatten(),
            'std': std_result.values.flatten()
        })
        
        return predictions, std_result


class RealTimePredictor:
    """실시간 예측기"""
    
    def __init__(self, 
                 model_path: Path,
                 config: TechConfig,
                 symbol: str):
        """
        Args:
            model_path: 학습된 모델 경로
            config: 설정
            symbol: 종목 코드
        """
        self.symbol = symbol
        self.config = config
        self.logger = get_logger('realtime_predictor')
        
        # 모델 로드
        self.model = PatchTST(config.model.to_dict())
        self.predictor = TechPredictor(
            self.model,
            config.model.to_dict(),
            model_path
        )
        
        # 스트리밍 데이터셋
        self.streaming_dataset = StreamingDataset(
            symbol=symbol,
            sequence_length=config.model.seq_len,
            features=self.predictor.feature_names or ['Open', 'High', 'Low', 'Close', 'Volume'],
            preprocessor=self.predictor.preprocessor
        )
        
        # 예측 기록
        self.prediction_history = []
        
    def update(self, new_data: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """새 데이터로 업데이트 및 예측"""
        # 스트리밍 데이터셋 업데이트
        self.streaming_dataset.update(new_data)
        
        # 충분한 데이터가 있으면 예측
        sequence = self.streaming_dataset.get_latest_sequence()
        if sequence is None:
            return None
            
        # 예측
        with torch.no_grad():
            prediction = self.predictor.model(sequence)
            
        # 후처리
        result = self.predictor.postprocess(prediction)
        
        # 예측 기록
        prediction_record = {
            'timestamp': datetime.now(),
            'input': new_data,
            'prediction': result.values[0, 0],
            'symbol': self.symbol
        }
        
        self.prediction_history.append(prediction_record)
        
        # 로깅
        self.logger.info(f"Prediction for {self.symbol}: {prediction_record['prediction']:.4f}")
        
        return prediction_record
        
    def get_latest_predictions(self, n: int = 10) -> List[Dict[str, Any]]:
        """최근 예측 기록 반환"""
        return self.prediction_history[-n:]
        
    def save_history(self, filepath: Path):
        """예측 기록 저장"""
        df = pd.DataFrame(self.prediction_history)
        df.to_csv(filepath, index=False)


def load_predictor(model_path: Path, 
                  config_path: Optional[Path] = None) -> TechPredictor:
    """저장된 모델에서 예측기 로드"""
    # 설정 로드
    if config_path:
        config = TechConfig(config_path)
    else:
        # 모델과 함께 저장된 설정 찾기
        config_file = model_path.parent.parent / 'config.json'
        if config_file.exists():
            with open(config_file, 'r') as f:
                config_dict = json.load(f)
            config = TechConfig()
            # config_dict에서 설정 복원
        else:
            config = TechConfig()
            
    # 모델 생성
    model = PatchTST(config.model.to_dict())
    
    # 예측기 생성
    predictor = TechPredictor(
        model=model,
        config=config.model.to_dict(),
        model_path=model_path
    )
    
    return predictor


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='Tech module prediction')
    parser.add_argument('--model', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--config', type=str, help='Config file path')
    parser.add_argument('--symbol', type=str, default='AAPL', help='Stock symbol')
    parser.add_argument('--mode', type=str, default='future', 
                       choices=['future', 'realtime', 'batch'],
                       help='Prediction mode')
    parser.add_argument('--n_days', type=int, default=30, help='Number of days to predict')
    parser.add_argument('--output', type=str, help='Output file path')
    
    args = parser.parse_args()
    
    # 예측기 로드
    predictor = load_predictor(Path(args.model), Path(args.config) if args.config else None)
    
    if args.mode == 'future':
        # 미래 예측
        predictions = predictor.predict_future(args.symbol, args.n_days)
        
        print(f"\nPredictions for {args.symbol} (next {args.n_days} days):")
        print(predictions)
        
        if args.output:
            predictions.to_csv(args.output)
            print(f"\nPredictions saved to: {args.output}")
            
    elif args.mode == 'realtime':
        # 실시간 예측 (데모)
        print(f"Starting real-time prediction for {args.symbol}...")
        print("Press Ctrl+C to stop")
        
        # 실시간 예측기 생성
        config = TechConfig(Path(args.config)) if args.config else TechConfig()
        rt_predictor = RealTimePredictor(Path(args.model), config, args.symbol)
        
        # 시뮬레이션 (실제로는 실시간 데이터 소스 연결)
        try:
            while True:
                # 더미 데이터 (실제로는 실시간 데이터)
                import random
                import time
                
                new_data = {
                    'Open': 150 + random.uniform(-2, 2),
                    'High': 152 + random.uniform(-2, 2),
                    'Low': 148 + random.uniform(-2, 2),
                    'Close': 151 + random.uniform(-2, 2),
                    'Volume': 1000000 + random.randint(-100000, 100000)
                }
                
                result = rt_predictor.update(new_data)
                if result:
                    print(f"[{result['timestamp']}] Prediction: {result['prediction']:.4f}")
                    
                time.sleep(1)  # 1초 대기
                
        except KeyboardInterrupt:
            print("\nStopping real-time prediction...")
            
            if args.output:
                rt_predictor.save_history(Path(args.output))
                print(f"History saved to: {args.output}")


if __name__ == '__main__':
    main()