from typing import Dict, Any, Optional, List, Union, Tuple
import torch
import torch.nn as nn
from pathlib import Path
import json
import shutil
from datetime import datetime
import logging
import pickle


class CheckpointManager:
    """체크포인트 저장 및 관리"""
    
    def __init__(self, checkpoint_dir: Union[str, Path],
                 max_checkpoints: int = 5,
                 save_best_only: bool = False):
        """
        Args:
            checkpoint_dir: 체크포인트 저장 디렉토리
            max_checkpoints: 최대 체크포인트 개수
            save_best_only: 최고 성능 모델만 저장
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.save_best_only = save_best_only
        
        self.best_metric = float('inf')
        self.checkpoint_history = []
        self._load_history()
        
    def save(self, 
             epoch: int,
             model: nn.Module,
             optimizer: torch.optim.Optimizer,
             scheduler: Optional[Any] = None,
             metrics: Optional[Dict[str, float]] = None,
             is_best: bool = False,
             **kwargs):
        """체크포인트 저장"""
        
        # 메트릭 기반 최고 모델 판단
        if metrics and 'val_loss' in metrics:
            current_metric = metrics['val_loss']
            if current_metric < self.best_metric:
                self.best_metric = current_metric
                is_best = True
                
        # save_best_only 모드에서는 최고 모델만 저장
        if self.save_best_only and not is_best:
            return
            
        # 체크포인트 데이터 구성
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat(),
            'model_config': getattr(model, 'config', {}),
        }
        
        # 스케줄러 상태 저장
        if scheduler is not None:
            if hasattr(scheduler, 'state_dict'):
                checkpoint['scheduler_state_dict'] = scheduler.state_dict()
                
        # 추가 정보 저장
        checkpoint.update(kwargs)
        
        # 파일명 생성
        if is_best:
            filename = 'best_model.pth'
        else:
            filename = f'checkpoint_epoch_{epoch}.pth'
            
        filepath = self.checkpoint_dir / filename
        
        # 저장
        torch.save(checkpoint, filepath)
        logging.info(f"Saved checkpoint: {filepath}")
        
        # 히스토리 업데이트
        self._update_history(epoch, filename, metrics, is_best)
        
        # 오래된 체크포인트 삭제
        if not self.save_best_only:
            self._cleanup_old_checkpoints()
            
    def load(self, 
             model: nn.Module,
             optimizer: Optional[torch.optim.Optimizer] = None,
             scheduler: Optional[Any] = None,
             checkpoint_name: Optional[str] = None,
             load_best: bool = True,
             map_location: Optional[Union[str, torch.device]] = None) -> Dict[str, Any]:
        """체크포인트 로드"""
        
        # 로드할 체크포인트 결정
        if checkpoint_name:
            filepath = self.checkpoint_dir / checkpoint_name
        elif load_best:
            filepath = self.checkpoint_dir / 'best_model.pth'
        else:
            # 가장 최근 체크포인트
            filepath = self._get_latest_checkpoint()
            
        if not filepath or not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")
            
        # 체크포인트 로드
        checkpoint = torch.load(filepath, map_location=map_location)
        
        # 모델 상태 로드
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 옵티마이저 상태 로드
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        # 스케줄러 상태 로드
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        logging.info(f"Loaded checkpoint from: {filepath}")
        
        return checkpoint
        
    def exists(self, checkpoint_name: str = 'best_model.pth') -> bool:
        """체크포인트 존재 여부 확인"""
        filepath = self.checkpoint_dir / checkpoint_name
        return filepath.exists()
        
    def get_checkpoint_info(self, checkpoint_name: str) -> Optional[Dict[str, Any]]:
        """체크포인트 정보 조회"""
        for info in self.checkpoint_history:
            if info['filename'] == checkpoint_name:
                return info
        return None
        
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """저장된 체크포인트 목록"""
        return self.checkpoint_history
        
    def _update_history(self, epoch: int, filename: str, 
                       metrics: Optional[Dict[str, float]], is_best: bool):
        """체크포인트 히스토리 업데이트"""
        info = {
            'epoch': epoch,
            'filename': filename,
            'metrics': metrics,
            'is_best': is_best,
            'timestamp': datetime.now().isoformat()
        }
        
        # 기존 항목 업데이트 또는 추가
        updated = False
        for i, item in enumerate(self.checkpoint_history):
            if item['filename'] == filename:
                self.checkpoint_history[i] = info
                updated = True
                break
                
        if not updated:
            self.checkpoint_history.append(info)
            
        # 히스토리 저장
        self._save_history()
        
    def _cleanup_old_checkpoints(self):
        """오래된 체크포인트 삭제"""
        # best_model.pth는 제외
        regular_checkpoints = [
            cp for cp in self.checkpoint_history 
            if cp['filename'] != 'best_model.pth'
        ]
        
        # 시간순 정렬
        regular_checkpoints.sort(key=lambda x: x['timestamp'], reverse=True)
        
        # 초과분 삭제
        if len(regular_checkpoints) > self.max_checkpoints:
            for cp in regular_checkpoints[self.max_checkpoints:]:
                filepath = self.checkpoint_dir / cp['filename']
                if filepath.exists():
                    filepath.unlink()
                    logging.info(f"Removed old checkpoint: {filepath}")
                    
            # 히스토리에서도 제거
            filenames_to_keep = {cp['filename'] for cp in regular_checkpoints[:self.max_checkpoints]}
            filenames_to_keep.add('best_model.pth')
            self.checkpoint_history = [
                cp for cp in self.checkpoint_history 
                if cp['filename'] in filenames_to_keep
            ]
            self._save_history()
            
    def _get_latest_checkpoint(self) -> Optional[Path]:
        """가장 최근 체크포인트 경로"""
        if not self.checkpoint_history:
            return None
            
        # 시간순 정렬
        sorted_history = sorted(
            self.checkpoint_history, 
            key=lambda x: x['timestamp'], 
            reverse=True
        )
        
        latest = sorted_history[0]
        return self.checkpoint_dir / latest['filename']
        
    def _save_history(self):
        """히스토리 파일 저장"""
        history_file = self.checkpoint_dir / 'checkpoint_history.json'
        with open(history_file, 'w') as f:
            json.dump(self.checkpoint_history, f, indent=2)
            
    def _load_history(self):
        """히스토리 파일 로드"""
        history_file = self.checkpoint_dir / 'checkpoint_history.json'
        if history_file.exists():
            with open(history_file, 'r') as f:
                self.checkpoint_history = json.load(f)


class ModelSnapshot:
    """모델 스냅샷 관리 (빠른 저장/로드)"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        self.snapshots = {}
        
    def save(self, name: str, model: nn.Module):
        """메모리에 스냅샷 저장"""
        self.snapshots[name] = {
            'state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
            'timestamp': datetime.now()
        }
        
    def load(self, name: str, model: nn.Module):
        """스냅샷에서 모델 복원"""
        if name not in self.snapshots:
            raise KeyError(f"Snapshot '{name}' not found")
            
        state_dict = self.snapshots[name]['state_dict']
        # 현재 디바이스로 이동
        device = next(model.parameters()).device
        state_dict = {k: v.to(device) for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict)
        
    def exists(self, name: str) -> bool:
        """스냅샷 존재 여부"""
        return name in self.snapshots
        
    def list_snapshots(self) -> List[str]:
        """저장된 스냅샷 목록"""
        return list(self.snapshots.keys())
        
    def clear(self, name: Optional[str] = None):
        """스냅샷 삭제"""
        if name:
            if name in self.snapshots:
                del self.snapshots[name]
        else:
            self.snapshots.clear()


class CheckpointResumer:
    """학습 재개를 위한 헬퍼 클래스"""
    
    @staticmethod
    def resume_training(checkpoint_path: Union[str, Path],
                       model: nn.Module,
                       optimizer: torch.optim.Optimizer,
                       scheduler: Optional[Any] = None,
                       device: Optional[torch.device] = None) -> Tuple[int, Dict[str, Any]]:
        """학습 재개"""
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 모델 로드
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 옵티마이저 로드
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 스케줄러 로드
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        # 시작 에폭
        start_epoch = checkpoint['epoch'] + 1
        
        # 메트릭 및 기타 정보
        info = {
            'metrics': checkpoint.get('metrics', {}),
            'timestamp': checkpoint.get('timestamp', ''),
            'history': checkpoint.get('history', {})
        }
        
        logging.info(f"Resumed training from epoch {start_epoch}")
        
        return start_epoch, info