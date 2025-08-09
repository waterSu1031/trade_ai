from typing import Dict, Any, Optional, List, Callable, Union
import time
import psutil
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import threading
from collections import deque
import warnings


class PerformanceMonitor:
    """성능 모니터링 클래스"""
    
    def __init__(self, window_size: int = 100):
        """내부 헬퍼 메서드"""
        self.window_size = window_size
        self.metrics = {}
        self.start_time = time.time()
        
    def start_timer(self, name: str):
        """타이머 시작"""
        self.metrics[f'{name}_start'] = time.time()
        
    def end_timer(self, name: str) -> float:
        """타이머 종료 및 소요 시간 반환"""
        if f'{name}_start' not in self.metrics:
            warnings.warn(f"Timer '{name}' was not started")
            return 0.0
            
        elapsed = time.time() - self.metrics[f'{name}_start']
        
        # 이동 평균 계산
        if f'{name}_times' not in self.metrics:
            self.metrics[f'{name}_times'] = deque(maxlen=self.window_size)
        self.metrics[f'{name}_times'].append(elapsed)
        
        return elapsed
        
    def get_average_time(self, name: str) -> float:
        """평균 소요 시간 반환"""
        if f'{name}_times' not in self.metrics:
            return 0.0
        times = self.metrics[f'{name}_times']
        return np.mean(times) if times else 0.0
        
    def get_stats(self, name: str) -> Dict[str, float]:
        """타이머 통계 반환"""
        if f'{name}_times' not in self.metrics:
            return {}
            
        times = list(self.metrics[f'{name}_times'])
        if not times:
            return {}
            
        return {
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'count': len(times)
        }
        
    def reset(self, name: Optional[str] = None):
        """메트릭 초기화"""
        if name:
            keys_to_remove = [k for k in self.metrics.keys() if k.startswith(name)]
            for key in keys_to_remove:
                del self.metrics[key]
        else:
            self.metrics.clear()


class ResourceMonitor:
    """시스템 리소스 모니터링"""
    
    def __init__(self, interval: float = 1.0):
        """내부 헬퍼 메서드"""
        self.interval = interval
        self.monitoring = False
        self.history = {
            'timestamp': [],
            'cpu_percent': [],
            'memory_percent': [],
            'memory_mb': [],
            'gpu_memory_mb': [],
            'gpu_utilization': []
        }
        self.monitor_thread = None
        
    def start(self):
        """모니터링 시작"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop(self):
        """모니터링 중지"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
            
    def _monitor_loop(self):
        """모니터링 루프"""
        while self.monitoring:
            # CPU 및 메모리
            self.history['timestamp'].append(datetime.now())
            self.history['cpu_percent'].append(psutil.cpu_percent())
            
            memory = psutil.virtual_memory()
            self.history['memory_percent'].append(memory.percent)
            self.history['memory_mb'].append(memory.used / 1024 / 1024)
            
            # GPU (CUDA 사용 가능한 경우)
            if torch.cuda.is_available():
                try:
                    gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024
                    self.history['gpu_memory_mb'].append(gpu_memory)
                    
                    # GPU 사용률 (NVIDIA-SMI 필요)
                    gpu_util = self._get_gpu_utilization()
                    self.history['gpu_utilization'].append(gpu_util)
                except:
                    self.history['gpu_memory_mb'].append(0)
                    self.history['gpu_utilization'].append(0)
            else:
                self.history['gpu_memory_mb'].append(0)
                self.history['gpu_utilization'].append(0)
                
            time.sleep(self.interval)
            
    def _get_gpu_utilization(self) -> float:
        """GPU 사용률 조회"""
        try:
            import nvidia_ml_py3 as nvml
            nvml.nvmlInit()
            handle = nvml.nvmlDeviceGetHandleByIndex(0)
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            return util.gpu
        except:
            return 0.0
            
    def get_current_stats(self) -> Dict[str, float]:
        """현재 리소스 상태"""
        memory = psutil.virtual_memory()
        stats = {
            'cpu_percent': psutil.cpu_percent(),
            'memory_percent': memory.percent,
            'memory_mb': memory.used / 1024 / 1024,
            'memory_available_mb': memory.available / 1024 / 1024
        }
        
        if torch.cuda.is_available():
            stats['gpu_memory_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
            stats['gpu_memory_cached_mb'] = torch.cuda.memory_reserved() / 1024 / 1024
            
        return stats
        
    def get_summary(self) -> Dict[str, Any]:
        """모니터링 요약"""
        if not self.history['timestamp']:
            return {}
            
        summary = {}
        for key in ['cpu_percent', 'memory_percent', 'memory_mb', 
                   'gpu_memory_mb', 'gpu_utilization']:
            values = self.history[key]
            if values:
                summary[key] = {
                    'mean': np.mean(values),
                    'max': np.max(values),
                    'min': np.min(values),
                    'std': np.std(values)
                }
                
        return summary
        
    def save_history(self, filepath: Union[str, Path]):
        """히스토리 저장"""
        with open(filepath, 'w') as f:
            # numpy 배열을 리스트로 변환
            history_serializable = {}
            for key, values in self.history.items():
                if key == 'timestamp':
                    history_serializable[key] = [ts.isoformat() for ts in values]
                else:
                    history_serializable[key] = list(values)
                    
            json.dump(history_serializable, f, indent=2)


class TrainingMonitor:
    """학습 과정 모니터링"""
    
    def __init__(self, log_dir: Optional[Union[str, Path]] = None):
        """내부 헬퍼 메서드"""
        self.log_dir = Path(log_dir) if log_dir else Path('./monitoring')
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.performance_monitor = PerformanceMonitor()
        self.resource_monitor = ResourceMonitor()
        
        self.epoch_times = []
        self.batch_times = []
        self.metrics_history = []
        
    def on_epoch_begin(self, epoch: int):
        """에폭 시작 시 호출"""
        self.performance_monitor.start_timer(f'epoch_{epoch}')
        self.current_epoch = epoch
        
    def on_epoch_end(self, epoch: int, metrics: Dict[str, float]):
        """에폭 종료 시 호출"""
        epoch_time = self.performance_monitor.end_timer(f'epoch_{epoch}')
        self.epoch_times.append(epoch_time)
        
        # 메트릭 기록
        self.metrics_history.append({
            'epoch': epoch,
            'metrics': metrics,
            'epoch_time': epoch_time,
            'timestamp': datetime.now().isoformat()
        })
        
        # 진행 상황 로그
        self._log_progress(epoch, metrics, epoch_time)
        
    def on_batch_begin(self, batch_idx: int):
        """배치 시작 시 호출"""
        self.performance_monitor.start_timer(f'batch_{batch_idx}')
        
    def on_batch_end(self, batch_idx: int):
        """배치 종료 시 호출"""
        batch_time = self.performance_monitor.end_timer(f'batch_{batch_idx}')
        self.batch_times.append(batch_time)
        
    def _log_progress(self, epoch: int, metrics: Dict[str, float], epoch_time: float):
        """진행 상황 로그"""
        # 예상 남은 시간 계산
        avg_epoch_time = np.mean(self.epoch_times)
        
        # 메트릭 문자열 생성
        metrics_str = ' - '.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
        
        print(f"Epoch {epoch} - {metrics_str} - Time: {epoch_time:.2f}s "
              f"(avg: {avg_epoch_time:.2f}s)")
              
    def get_training_summary(self) -> Dict[str, Any]:
        """학습 요약"""
        summary = {
            'total_epochs': len(self.epoch_times),
            'total_time': sum(self.epoch_times),
            'average_epoch_time': np.mean(self.epoch_times) if self.epoch_times else 0,
            'average_batch_time': np.mean(self.batch_times) if self.batch_times else 0,
        }
        
        # 최고 메트릭 찾기
        if self.metrics_history:
            best_metrics = {}
            for record in self.metrics_history:
                for metric_name, value in record['metrics'].items():
                    if metric_name not in best_metrics:
                        best_metrics[metric_name] = {
                            'value': value,
                            'epoch': record['epoch']
                        }
                    else:
                        # loss는 작을수록 좋음
                        if 'loss' in metric_name:
                            if value < best_metrics[metric_name]['value']:
                                best_metrics[metric_name] = {
                                    'value': value,
                                    'epoch': record['epoch']
                                }
                        else:
                            if value > best_metrics[metric_name]['value']:
                                best_metrics[metric_name] = {
                                    'value': value,
                                    'epoch': record['epoch']
                                }
                                
            summary['best_metrics'] = best_metrics
            
        return summary
        
    def save_monitoring_data(self):
        """모니터링 데이터 저장"""
        # 학습 히스토리
        history_file = self.log_dir / 'training_history.json'
        with open(history_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
            
        # 리소스 히스토리
        if self.resource_monitor.history['timestamp']:
            resource_file = self.log_dir / 'resource_history.json'
            self.resource_monitor.save_history(resource_file)
            
        # 요약
        summary_file = self.log_dir / 'training_summary.json'
        summary = self.get_training_summary()
        summary['resource_summary'] = self.resource_monitor.get_summary()
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)


class ModelProfiler:
    """모델 프로파일링"""
    
    @staticmethod
    def profile_model(model: torch.nn.Module, 
                     input_shape: Tuple[int, ...],
                     device: str = 'cpu',
                     num_runs: int = 100) -> Dict[str, Any]:
        """모델 성능 프로파일링"""
        model.eval()
        model.to(device)
        
        # 더미 입력 생성
        dummy_input = torch.randn(input_shape).to(device)
        
        # Warm-up
        for _ in range(10):
            with torch.no_grad():
                _ = model(dummy_input)
                
        # 시간 측정
        if device == 'cuda':
            torch.cuda.synchronize()
            
        times = []
        for _ in range(num_runs):
            start = time.time()
            with torch.no_grad():
                _ = model(dummy_input)
            if device == 'cuda':
                torch.cuda.synchronize()
            times.append(time.time() - start)
            
        # 메모리 사용량
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            with torch.no_grad():
                _ = model(dummy_input)
                
            memory_allocated = torch.cuda.memory_allocated() / 1024 / 1024  # MB
            memory_reserved = torch.cuda.memory_reserved() / 1024 / 1024  # MB
        else:
            memory_allocated = 0
            memory_reserved = 0
            
        # 파라미터 수 계산
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'inference_time': {
                'mean': np.mean(times) * 1000,  # ms
                'std': np.std(times) * 1000,
                'min': np.min(times) * 1000,
                'max': np.max(times) * 1000
            },
            'throughput': num_runs / sum(times),  # samples/sec
            'memory': {
                'allocated_mb': memory_allocated,
                'reserved_mb': memory_reserved
            },
            'parameters': {
                'total': total_params,
                'trainable': trainable_params,
                'non_trainable': total_params - trainable_params
            }
        }