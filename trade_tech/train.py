import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import argparse
from datetime import datetime
import json

from .config import TechConfig, get_preset_config
from .models.patch_tst import PatchTST
from .data.dataset import TechTimeSeriesDataset, MultiSymbolDataset
from ..common.base.trainer import BaseTrainer
from ..common.training.optimizer import OptimizerFactory
from ..common.training.scheduler import SchedulerFactory
from ..common.training.checkpoint import CheckpointManager
from ..common.training.early_stopping import EarlyStopping
from ..common.evaluation.metrics import MetricsCalculator, TradingMetrics
from ..common.utils.logger import ExperimentLogger
from ..common.utils.monitor import TrainingMonitor
from ..common.utils.registry import GlobalRegistry


class TechTrainer(BaseTrainer):
    """Tech 모듈 전용 트레이너"""
    
    def __init__(self, 
        """내부 헬퍼 메서드"""
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 config: Optional[Dict[str, Any]] = None):
        super().__init__(model, train_loader, val_loader, config)
        
        # 메트릭 계산기
        self.metrics_calculator = MetricsCalculator(task_type='time_series')
        
        # 스케일러 (역변환용)
        if hasattr(train_loader.dataset, 'get_scaler'):
            self.scaler = train_loader.dataset.get_scaler()
        else:
            self.scaler = None
            
    def train_epoch(self) -> Dict[str, float]:
        """한 에폭 학습"""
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
            
        # 에폭 메트릭 계산
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        # 역변환 (원래 스케일로)
        if self.scaler:
            # 예측과 타겟을 원래 shape로 변환
            pred_shape = all_predictions.shape
            all_predictions = all_predictions.reshape(-1, pred_shape[-1])
            all_targets = all_targets.reshape(-1, pred_shape[-1])
            
            # 역변환
            all_predictions = self.scaler.inverse_transform(all_predictions)
            all_targets = self.scaler.inverse_transform(all_targets)
            
            # 원래 shape로 복원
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
        """검증 수행"""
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
        if all_predictions.shape[-1] == 1:  # 단일 타겟
            returns = np.diff(all_predictions.flatten()) / all_predictions.flatten()[:-1]
            trading_metrics = TradingMetrics.calculate_all_metrics(returns)
            metrics.update({f'trading_{k}': v for k, v in trading_metrics.items()})
            
        return metrics


def create_data_loaders(config: TechConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """데이터 로더 생성"""
    # 데이터셋 생성
    if isinstance(config.data.symbol, list):
        # 다중 종목
        dataset = MultiSymbolDataset(
            symbols=config.data.symbol,
            config=config.data.to_dict(),
            mode='train'
        )
    else:
        # 단일 종목
        dataset = TechTimeSeriesDataset(
            config=config.data.to_dict(),
            mode='train'
        )
        
    # 분할
    total_size = len(dataset)
    train_size = int(total_size * config.data.train_split)
    val_size = int(total_size * config.data.val_split)
    test_size = total_size - train_size - val_size
    
    # 시계열은 순서가 중요하므로 random_split 대신 순차 분할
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


def train_model(config: TechConfig, 
                experiment_name: Optional[str] = None) -> Dict[str, Any]:
    """모델 학습"""
    
    # 실험 이름 설정
    if experiment_name is None:
        experiment_name = f"tech_{config.data.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
    # 로거 및 모니터 설정
    logger = ExperimentLogger(experiment_name)
    monitor = TrainingMonitor(log_dir=logger.log_dir)
    
    # 설정 로그
    logger.log_config(config.to_dict())
    
    # 데이터 로더 생성
    print("Loading data...")
    train_loader, val_loader, test_loader = create_data_loaders(config)
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")
    
    # 모델 생성
    print("Creating model...")
    # 입력 차원 계산 (데이터셋에서 가져오기)
    sample_batch = next(iter(train_loader))
    config.model.input_dim = sample_batch['sequence'].shape[-1]
    config.model.n_features = config.model.input_dim
    
    model = PatchTST(config.model.to_dict())
    print(f"Model parameters: {model.count_parameters():,}")
    
    # 트레이너 생성
    trainer = TechTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.training.to_dict()
    )
    
    # 체크포인트 매니저
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=logger.log_dir / 'checkpoints',
        max_checkpoints=5
    )
    
    # 조기 종료
    early_stopping = EarlyStopping(
        patience=config.training.early_stopping_patience,
        mode='min',
        verbose=True
    )
    
    # 리소스 모니터링 시작
    monitor.resource_monitor.start()
    
    # 학습 시작
    print("Starting training...")
    best_val_loss = float('inf')
    
    for epoch in range(config.training.epochs):
        # 에폭 시작
        monitor.on_epoch_begin(epoch)
        
        # 학습
        train_metrics = trainer.train_epoch()
        
        # 검증
        val_metrics = trainer.validate()
        
        # 로깅
        logger.log_metrics(epoch, train_metrics, phase='train')
        logger.log_metrics(epoch, val_metrics, phase='val')
        
        # 에폭 종료
        monitor.on_epoch_end(epoch, {**train_metrics, **val_metrics})
        
        # 체크포인트 저장
        is_best = val_metrics['loss'] < best_val_loss
        if is_best:
            best_val_loss = val_metrics['loss']
            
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
            break
            
    # 리소스 모니터링 종료
    monitor.resource_monitor.stop()
    
    # 테스트 평가
    print("Evaluating on test set...")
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
    
    # 최종 요약
    summary = {
        'experiment_name': experiment_name,
        'config': config.to_dict(),
        'best_val_loss': best_val_loss,
        'test_metrics': test_metrics,
        'training_summary': monitor.get_training_summary(),
        'resource_summary': monitor.resource_monitor.get_summary()
    }
    
    # 요약 저장
    logger.log_summary()
    monitor.save_monitoring_data()
    
    with open(logger.log_dir / 'final_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
        
    print(f"\nTraining completed. Results saved to: {logger.log_dir}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test loss: {test_metrics['loss']:.4f}")
    
    return summary


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='Train Tech module')
    parser.add_argument('--config', type=str, help='Config file path')
    parser.add_argument('--preset', type=str, help='Use preset configuration')
    parser.add_argument('--symbol', type=str, default='AAPL', help='Stock symbol')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--learning_rate', type=float, help='Learning rate')
    parser.add_argument('--experiment_name', type=str, help='Experiment name')
    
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
    
    # 학습 실행
    train_model(config, args.experiment_name)


if __name__ == '__main__':
    main()