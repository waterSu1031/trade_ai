"""
학습 파이프라인
모델 학습, 평가, 저장을 담당
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import json
import yaml
from datetime import datetime
import logging
import mlflow
import optuna
from dataclasses import dataclass, asdict

from pipelines.data_pipeline import DataPipeline, DataConfig
from mlops.mlflow.mlflow_tracker import MLflowTracker


@dataclass
class TrainingConfig:
    """학습 파이프라인 설정"""
    # 데이터 설정
    symbol: str
    start_date: str
    end_date: str
    
    # 모델 설정
    model_type: str = 'patch_tst'
    seq_len: int = 336
    pred_len: int = 96
    patch_len: int = 16
    n_heads: int = 8
    n_layers: int = 3
    d_model: int = 128
    d_ff: int = 256
    dropout: float = 0.2
    
    # 학습 설정
    batch_size: int = 32
    learning_rate: float = 0.001
    epochs: int = 100
    early_stopping_patience: int = 10
    gradient_clip_val: float = 1.0
    
    # 최적화 설정
    optimizer: str = 'adam'
    scheduler: str = 'cosine'
    weight_decay: float = 0.0001
    
    # 실험 설정
    experiment_name: str = None
    run_name: str = None
    use_mlflow: bool = True
    use_optuna: bool = False
    n_trials: int = 20


class TrainingPipeline:
    """모델 학습 파이프라인"""
    
    def __init__(self, config: TrainingConfig):
        """내부 헬퍼 메서드"""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # MLflow 설정
        if config.use_mlflow:
            mlflow_config_path = Path('configs/mlflow_config.yaml')
            self.tracker = MLflowTracker(str(mlflow_config_path))
        else:
            self.tracker = None
    
    def prepare_data(self) -> Dict[str, Any]:
        """데이터 준비"""
        # 데이터 파이프라인 실행
        data_config = DataConfig(
            symbol=self.config.symbol,
            start_date=self.config.start_date,
            end_date=self.config.end_date
        )
        
        data_pipeline = DataPipeline(data_config)
        data = data_pipeline.run()
        
        return data
    
    def create_model(self, n_features: int) -> torch.nn.Module:
        """모델 생성"""
        # 동적 import
        if self.config.model_type == 'patch_tst':
            from trade_tech.models.patch_tst import PatchTST
            
            model_config = {
                'seq_len': self.config.seq_len,
                'pred_len': self.config.pred_len,
                'patch_len': self.config.patch_len,
                'n_features': n_features,
                'd_model': self.config.d_model,
                'n_heads': self.config.n_heads,
                'n_layers': self.config.n_layers,
                'd_ff': self.config.d_ff,
                'dropout': self.config.dropout
            }
            
            model = PatchTST(model_config)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
        
        return model
    
    def train_model(self, model: torch.nn.Module, 
                   train_data: pd.DataFrame,
                   val_data: pd.DataFrame) -> Dict[str, float]:
        """모델 학습"""
        # 데이터를 텐서로 변환
        X_train = torch.FloatTensor(train_data.values)
        X_val = torch.FloatTensor(val_data.values)
        
        # 시퀀스 생성 (간단한 예시)
        train_sequences = self._create_sequences(X_train)
        val_sequences = self._create_sequences(X_val)
        
        # 데이터로더 생성
        train_loader = torch.utils.data.DataLoader(
            train_sequences,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_sequences,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        # 옵티마이저 설정
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # 스케줄러 설정
        if self.config.scheduler == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config.epochs
            )
        else:
            scheduler = None
        
        # 학습 루프
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.epochs):
            # 학습
            model.train()
            train_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                
                # 모델 예측
                predictions = model(batch['sequence'])
                loss = model.loss(predictions, batch['target'])
                
                # 역전파
                loss.backward()
                
                # 그래디언트 클리핑
                if self.config.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        self.config.gradient_clip_val
                    )
                
                optimizer.step()
                train_loss += loss.item()
            
            # 검증
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    predictions = model(batch['sequence'])
                    loss = model.loss(predictions, batch['target'])
                    val_loss += loss.item()
            
            # 평균 손실
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            # MLflow 로깅
            if self.tracker:
                self.tracker.log_metrics({
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'learning_rate': optimizer.param_groups[0]['lr']
                }, step=epoch)
            
            # 스케줄러 업데이트
            if scheduler:
                scheduler.step()
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                # 베스트 모델 저장
                if self.tracker:
                    self.tracker.log_model(
                        model,
                        artifact_path="best_model"
                    )
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            self.logger.info(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
        
        return {
            'best_val_loss': best_val_loss,
            'final_train_loss': train_loss,
            'epochs_trained': epoch + 1
        }
    
    def _create_sequences(self, data: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        """시퀀스 데이터 생성"""
        sequences = []
        
        for i in range(len(data) - self.config.seq_len - self.config.pred_len):
            sequence = data[i:i + self.config.seq_len]
            target = data[i + self.config.seq_len:i + self.config.seq_len + self.config.pred_len]
            
            sequences.append({
                'sequence': sequence,
                'target': target
            })
        
        return sequences
    
    def evaluate_model(self, model: torch.nn.Module, 
                      test_data: pd.DataFrame) -> Dict[str, float]:
        """모델 평가"""
        X_test = torch.FloatTensor(test_data.values)
        test_sequences = self._create_sequences(X_test)
        
        test_loader = torch.utils.data.DataLoader(
            test_sequences,
            batch_size=self.config.batch_size,
            shuffle=False
        )
        
        model.eval()
        test_loss = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                predictions = model(batch['sequence'])
                loss = model.loss(predictions, batch['target'])
                test_loss += loss.item()
                
                all_predictions.append(predictions.numpy())
                all_targets.append(batch['target'].numpy())
        
        test_loss /= len(test_loader)
        
        # 추가 메트릭 계산
        all_predictions = np.concatenate(all_predictions)
        all_targets = np.concatenate(all_targets)
        
        rmse = np.sqrt(np.mean((all_predictions - all_targets) ** 2))
        mae = np.mean(np.abs(all_predictions - all_targets))
        
        metrics = {
            'test_loss': test_loss,
            'test_rmse': rmse,
            'test_mae': mae
        }
        
        # MLflow 로깅
        if self.tracker:
            self.tracker.log_metrics(metrics)
        
        return metrics
    
    def optimize_hyperparameters(self) -> Dict[str, Any]:
        """Optuna를 사용한 하이퍼파라미터 최적화"""
        def objective(trial):
            """objective 함수"""
            # 하이퍼파라미터 샘플링
            self.config.learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 1e-2)
            self.config.batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
            self.config.dropout = trial.suggest_uniform('dropout', 0.1, 0.5)
            self.config.n_heads = trial.suggest_categorical('n_heads', [4, 8, 16])
            self.config.n_layers = trial.suggest_int('n_layers', 2, 4)
            
            # 데이터 준비
            data = self.prepare_data()
            
            # 모델 생성
            n_features = data['train'].shape[1]
            model = self.create_model(n_features)
            
            # 학습
            results = self.train_model(model, data['train'], data['val'])
            
            return results['best_val_loss']
        
        # Optuna 스터디 생성
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=self.config.n_trials)
        
        # 최적 파라미터
        best_params = study.best_params
        self.logger.info(f"Best parameters: {best_params}")
        
        # MLflow 로깅
        if self.tracker:
            self.tracker.log_params(best_params)
        
        return best_params
    
    def run(self) -> Dict[str, Any]:
        """전체 파이프라인 실행"""
        # 실험 이름 설정
        if self.config.experiment_name is None:
            self.config.experiment_name = f"{self.config.model_type}_{self.config.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # MLflow 실행 시작
        if self.tracker:
            self.tracker.start_run(run_name=self.config.run_name)
            
            # 설정 로깅
            self.tracker.log_params(asdict(self.config))
            self.tracker.log_dict(asdict(self.config), 'training_config')
        
        try:
            # 하이퍼파라미터 최적화 (선택적)
            if self.config.use_optuna:
                best_params = self.optimize_hyperparameters()
                # 최적 파라미터로 설정 업데이트
                for key, value in best_params.items():
                    setattr(self.config, key, value)
            
            # 데이터 준비
            self.logger.info("Preparing data...")
            data = self.prepare_data()
            
            # 모델 생성
            self.logger.info("Creating model...")
            n_features = data['train'].shape[1]
            model = self.create_model(n_features)
            
            # 모델 정보 로깅
            if self.tracker:
                self.tracker.log_metrics({
                    'model_parameters': sum(p.numel() for p in model.parameters()),
                    'n_features': n_features
                })
            
            # 학습
            self.logger.info("Training model...")
            train_results = self.train_model(model, data['train'], data['val'])
            
            # 평가
            self.logger.info("Evaluating model...")
            test_results = self.evaluate_model(model, data['test'])
            
            # 최종 결과
            results = {
                **train_results,
                **test_results,
                'experiment_name': self.config.experiment_name,
                'model_type': self.config.model_type,
                'symbol': self.config.symbol
            }
            
            # 최종 모델 저장
            if self.tracker:
                self.tracker.log_model(
                    model,
                    artifact_path="final_model",
                    registered_model_name=f"{self.config.model_type}_{self.config.symbol}"
                )
                
                # 결과 요약 저장
                self.tracker.log_dict(results, 'results_summary')
            
            self.logger.info(f"Pipeline completed successfully!")
            self.logger.info(f"Results: {results}")
            
            return results
            
        finally:
            # MLflow 실행 종료
            if self.tracker:
                self.tracker.end_run()


if __name__ == '__main__':
    # 테스트 실행
    config = TrainingConfig(
        symbol='AAPL',
        start_date='2020-01-01',
        end_date='2024-01-01',
        epochs=10,
        use_optuna=False
    )
    
    pipeline = TrainingPipeline(config)
    results = pipeline.run()
    
    print(f"Training completed!")
    print(f"Best validation loss: {results['best_val_loss']:.4f}")
    print(f"Test RMSE: {results['test_rmse']:.4f}")