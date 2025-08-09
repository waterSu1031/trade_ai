"""
DDflow 통합된 학습 스크립트
기존 train.py를 DDflow 추적 기능과 통합
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import argparse
from datetime import datetime
import json
import yaml
import sys
import os

# 프로젝트 루트를 Python path에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from trade_tech.config import TechConfig, get_preset_config
    from trade_tech.models.patch_tst import PatchTST
    from trade_tech.data.dataset import TechTimeSeriesDataset
except ImportError:
    # 상대 경로로 시도
    from .config import TechConfig, get_preset_config
    from .models.patch_tst import PatchTST
    from .data.dataset import TechTimeSeriesDataset

try:
    from common.base.trainer import BaseTrainer
    from common.training.checkpoint import CheckpointManager
    from common.training.early_stopping import EarlyStopping
    from common.evaluation.metrics import MetricsCalculator, TradingMetrics
    from common.utils.logger import get_logger
except ImportError:
    # 상대 경로로 시도
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from common.base.trainer import BaseTrainer
    from common.training.checkpoint import CheckpointManager
    from common.training.early_stopping import EarlyStopping
    from common.evaluation.metrics import MetricsCalculator, TradingMetrics
    from common.utils.logger import get_logger

# MLflow 통합 (Docker 환경과 로컬 환경 모두 지원)
try:
    from mlops.mlflow.mlflow_tracker import MLflowTracker
except ImportError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mlops.mlflow.mlflow_tracker import MLflowTracker


class DDflowTechTrainer(BaseTrainer):
    """DDflow 통합 Tech 모듈 트레이너"""
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 config: Optional[Dict[str, Any]] = None,
                 mlflow_tracker: Optional[MLflowTracker] = None):
        """DDflow 추적 기능이 통합된 트레이너를 초기화"""
        super().__init__(model, train_loader, val_loader, config)
        
        self.mlflow_tracker = mlflow_tracker
        self.metrics_calculator = MetricsCalculator(task_type='time_series')
        self.logger = get_logger('MLflowTechTrainer')
        
        # 스케일러 (역변환용)
        if hasattr(train_loader.dataset, 'get_scaler'):
            self.scaler = train_loader.dataset.get_scaler()
        else:
            self.scaler = None
            
    def train_epoch(self) -> Dict[str, float]:
        """한 에폭 학습 (MLflow 로깅 포함)"""
        self.model.train()
        epoch_loss = 0.0
        all_predictions = []
        all_targets = []
        
        for batch_idx, batch in enumerate(self.train_loader):
            # 데이터 추출
            sequences = batch['sequence'].to(self.device)
            targets = batch['target'].to(self.device)
            
            # 순전파
            self.optimizer.zero_grad()
            predictions = self.model(sequences)
            
            # 손실 계산
            loss = self.model.loss(predictions, targets)
            
            # 역전파
            loss.backward()
            
            # 그래디언트 클리핑
            if self.config.get('gradient_clip_val', 0) > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['gradient_clip_val']
                )
                
            self.optimizer.step()
            
            # 기록
            epoch_loss += loss.item()
            all_predictions.append(predictions.detach().cpu())
            all_targets.append(targets.detach().cpu())
            
            # 배치별 로깅 (선택적)
            if batch_idx % 10 == 0 and self.mlflow_tracker:
                self.mlflow_tracker.log_metrics({
                    'batch_loss': loss.item()
                }, step=self.global_step)
                self.global_step += 1
            
        # 에폭 메트릭 계산
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        # 역변환
        if self.scaler:
            pred_shape = all_predictions.shape
            all_predictions = all_predictions.reshape(-1, pred_shape[-1])
            all_targets = all_targets.reshape(-1, pred_shape[-1])
            
            all_predictions = self.scaler.inverse_transform(all_predictions)
            all_targets = self.scaler.inverse_transform(all_targets)
            
            all_predictions = all_predictions.reshape(pred_shape)
            all_targets = all_targets.reshape(pred_shape)
            
        # 메트릭 계산
        metrics = self.metrics_calculator.calculate(
            all_targets.flatten(), 
            all_predictions.flatten()
        )
        metrics['loss'] = epoch_loss / len(self.train_loader)
        
        return metrics
        
    def validate(self) -> Dict[str, float]:
        """검증 수행 (MLflow 로깅 포함)"""
        self.model.eval()
        val_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                sequences = batch['sequence'].to(self.device)
                targets = batch['target'].to(self.device)
                
                predictions = self.model(sequences)
                loss = self.model.loss(predictions, targets)
                
                val_loss += loss.item()
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())
                
        # 메트릭 계산
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        # 역변환
        if self.scaler:
            pred_shape = all_predictions.shape
            all_predictions = all_predictions.reshape(-1, pred_shape[-1])
            all_targets = all_targets.reshape(-1, pred_shape[-1])
            
            all_predictions = self.scaler.inverse_transform(all_predictions)
            all_targets = self.scaler.inverse_transform(all_targets)
            
            all_predictions = all_predictions.reshape(pred_shape)
            all_targets = all_targets.reshape(pred_shape)
            
        metrics = self.metrics_calculator.calculate(
            all_targets.flatten(), 
            all_predictions.flatten()
        )
        metrics['loss'] = val_loss / len(self.val_loader)
        
        # 트레이딩 메트릭 추가
        if all_predictions.shape[-1] == 1:
            returns = np.diff(all_predictions.flatten()) / all_predictions.flatten()[:-1]
            trading_metrics = TradingMetrics.calculate_all_metrics(returns)
            metrics.update({f'trading_{k}': v for k, v in trading_metrics.items()})
            
        return metrics


def create_data_loaders(config: TechConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """데이터 로더 생성"""
    # 데이터셋 생성
    dataset = TechTimeSeriesDataset(
        config=config.data.to_dict(),
        mode='train'
    )
    
    # 분할
    total_size = len(dataset)
    train_size = int(total_size * config.data.train_split)
    val_size = int(total_size * config.data.val_split)
    test_size = total_size - train_size - val_size
    
    # 시계열은 순서가 중요하므로 순차 분할
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, train_size + val_size))
    test_indices = list(range(train_size + val_size, total_size))
    
    # 서브셋 생성
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    # 데이터 로더
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def train_with_ddflow(config: TechConfig, 
                      experiment_name: Optional[str] = None) -> Dict[str, Any]:
    """MLflow 통합 모델 학습"""
    
    # 로거 설정
    logger = get_logger('train_mlflow')
    
    # MLflow 트래커 초기화
    mlflow_config_path = Path(__file__).parent.parent / 'configs' / 'mlflow_config.yaml'
    tracker = MLflowTracker(str(mlflow_config_path))
    
    # 실험 이름 설정
    if experiment_name is None:
        experiment_name = f"tech_{config.data.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # MLflow 실행 시작
    with tracker:
        # 설정 로깅
        tracker.log_params({
            'model': config.model.to_dict(),
            'training': config.training.to_dict(),
            'data': config.data.to_dict()
        })
        
        # 설정 파일 저장
        tracker.log_dict(config.to_dict(), 'full_config')
        
        # 데이터 로더 생성
        logger.info("Loading data...")
        train_loader, val_loader, test_loader = create_data_loaders(config)
        logger.info(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")
        
        # 데이터셋 정보 로깅
        tracker.log_metrics({
            'train_size': len(train_loader.dataset),
            'val_size': len(val_loader.dataset),
            'test_size': len(test_loader.dataset)
        })
        
        # 모델 생성
        logger.info("Creating model...")
        sample_batch = next(iter(train_loader))
        config.model.input_dim = sample_batch['sequence'].shape[-1]
        config.model.n_features = config.model.input_dim
        
        model = PatchTST(config.model.to_dict())
        logger.info(f"Model parameters: {model.count_parameters():,}")
        
        # 모델 정보 로깅
        tracker.log_metrics({
            'model_parameters': model.count_parameters(),
            'model_size_mb': model.get_model_size()
        })
        
        # 트레이너 생성
        trainer = MLflowTechTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config.training.to_dict(),
            mlflow_tracker=tracker
        )
        trainer.global_step = 0
        
        # 체크포인트 매니저
        checkpoint_dir = Path('checkpoints') / experiment_name
        checkpoint_manager = CheckpointManager(
            checkpoint_dir=checkpoint_dir,
            max_checkpoints=5
        )
        
        # 조기 종료
        early_stopping = EarlyStopping(
            patience=config.training.early_stopping_patience,
            mode='min',
            verbose=True
        )
        
        # 학습 시작
        logger.info("Starting training...")
        best_val_loss = float('inf')
        
        for epoch in range(config.training.epochs):
            logger.info(f"Epoch {epoch+1}/{config.training.epochs}")
            
            # 학습
            train_metrics = trainer.train_epoch()
            
            # 검증
            val_metrics = trainer.validate()
            
            # MLflow 메트릭 로깅
            all_metrics = {
                **{f'train_{k}': v for k, v in train_metrics.items()},
                **{f'val_{k}': v for k, v in val_metrics.items()}
            }
            tracker.log_metrics(all_metrics, step=epoch)
            
            # 로그 출력
            logger.info(f"Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}")
            
            # 체크포인트 저장
            is_best = val_metrics['loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['loss']
                # MLflow에 모델 저장
                tracker.log_model(
                    model,
                    artifact_path="best_model",
                    registered_model_name="PatchTST-Trading"
                )
                
            checkpoint_manager.save(
                epoch=epoch,
                model=model,
                optimizer=trainer.optimizer,
                scheduler=trainer.scheduler,
                metrics=val_metrics,
                is_best=is_best
            )
            
            # 조기 종료 체크
            if early_stopping(val_metrics['loss'], model):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # 테스트 평가
        logger.info("Evaluating on test set...")
        model.eval()
        test_loss = 0.0
        test_predictions = []
        test_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                sequences = batch['sequence'].to(trainer.device)
                targets = batch['target'].to(trainer.device)
                
                predictions = model(sequences)
                loss = model.loss(predictions, targets)
                
                test_loss += loss.item()
                test_predictions.append(predictions.cpu())
                test_targets.append(targets.cpu())
        
        # 테스트 메트릭
        test_predictions = torch.cat(test_predictions, dim=0).numpy()
        test_targets = torch.cat(test_targets, dim=0).numpy()
        
        test_metrics = trainer.metrics_calculator.calculate(
            test_targets.flatten(),
            test_predictions.flatten()
        )
        test_metrics['loss'] = test_loss / len(test_loader)
        
        # 테스트 메트릭 로깅
        tracker.log_metrics({f'test_{k}': v for k, v in test_metrics.items()})
        
        # 최종 모델 저장
        tracker.log_model(
            model,
            artifact_path="final_model",
            input_example=sample_batch['sequence'][:1]
        )
        
        # 코드 스냅샷 저장
        tracker.log_code(source_dir=".")
        
        # 최종 요약
        summary = {
            'experiment_name': experiment_name,
            'run_id': tracker.run.info.run_id,
            'best_val_loss': best_val_loss,
            'test_metrics': test_metrics,
            'model_params': model.count_parameters(),
            'total_epochs': epoch + 1
        }
        
        tracker.log_dict(summary, 'training_summary')
        
        logger.info(f"Training completed. Run ID: {tracker.run.info.run_id}")
        logger.info(f"Best validation loss: {best_val_loss:.4f}")
        logger.info(f"Test loss: {test_metrics['loss']:.4f}")
    
    return summary


def main():
    """DDflow와 통합된 학습 스크립트의 메인 실행 함수"""
    parser = argparse.ArgumentParser(description='Train Tech module with MLflow')
    parser.add_argument('--config', type=str, help='Config file path')
    parser.add_argument('--preset', type=str, help='Use preset configuration')
    parser.add_argument('--symbol', type=str, default='AAPL', help='Stock symbol')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--learning_rate', type=float, help='Learning rate')
    parser.add_argument('--experiment_name', type=str, help='MLflow experiment name')
    
    args = parser.parse_args()
    
    # 설정 로드
    if args.config:
        config = TechConfig(Path(args.config))
    elif args.preset:
        config = get_preset_config(args.preset)
    else:
        config = TechConfig()
    
    # 커맨드라인 인자로 오버라이드
    if args.symbol:
        config.data.symbol = args.symbol
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    
    # 설정 검증
    config.validate()
    
    # MLflow 학습 실행
    train_with_mlflow(config, args.experiment_name)


if __name__ == '__main__':
    main()