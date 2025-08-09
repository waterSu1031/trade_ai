import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Union, Dict, Any
import json
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
import colorlog


class Logger:
    """커스텀 로거 클래스"""
    
    def __init__(self, 
                 name: str,
                 log_dir: Optional[Union[str, Path]] = None,
                 level: str = 'INFO',
                 console: bool = True,
                 file: bool = True,
                 format_string: Optional[str] = None):
        """
        Args:
            name: 로거 이름
            log_dir: 로그 파일 디렉토리
            level: 로그 레벨
            console: 콘솔 출력 여부
            file: 파일 출력 여부
            format_string: 로그 포맷 문자열
        """
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        self.logger.handlers = []  # 기존 핸들러 제거
        
        # 로그 디렉토리 설정
        if log_dir:
            self.log_dir = Path(log_dir)
            self.log_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.log_dir = Path('./logs')
            self.log_dir.mkdir(parents=True, exist_ok=True)
            
        # 포맷 설정
        if format_string is None:
            self.format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        else:
            self.format_string = format_string
            
        # 핸들러 추가
        if console:
            self._add_console_handler()
        if file:
            self._add_file_handler()
            
    def _add_console_handler(self):
        """콘솔 핸들러 추가 (컬러 지원)"""
        console_handler = colorlog.StreamHandler(sys.stdout)
        
        # 컬러 포맷
        color_format = colorlog.ColoredFormatter(
            '%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            log_colors={
                'DEBUG': 'cyan',
                'INFO': 'green',
                'WARNING': 'yellow',
                'ERROR': 'red',
                'CRITICAL': 'red,bg_white',
            }
        )
        
        console_handler.setFormatter(color_format)
        self.logger.addHandler(console_handler)
        
    def _add_file_handler(self):
        """파일 핸들러 추가"""
        # 일반 로그 파일
        log_file = self.log_dir / f'{self.name}.log'
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5
        )
        file_handler.setFormatter(logging.Formatter(self.format_string))
        self.logger.addHandler(file_handler)
        
        # 에러 로그 파일
        error_file = self.log_dir / f'{self.name}_error.log'
        error_handler = RotatingFileHandler(
            error_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(logging.Formatter(self.format_string))
        self.logger.addHandler(error_handler)
        
    def debug(self, message: str, **kwargs):
        """디버그 로그"""
        self.logger.debug(message, **kwargs)
        
    def info(self, message: str, **kwargs):
        """정보 로그"""
        self.logger.info(message, **kwargs)
        
    def warning(self, message: str, **kwargs):
        """경고 로그"""
        self.logger.warning(message, **kwargs)
        
    def error(self, message: str, **kwargs):
        """에러 로그"""
        self.logger.error(message, **kwargs)
        
    def critical(self, message: str, **kwargs):
        """크리티컬 로그"""
        self.logger.critical(message, **kwargs)
        
    def exception(self, message: str, **kwargs):
        """예외 로그 (스택 트레이스 포함)"""
        self.logger.exception(message, **kwargs)


class StructuredLogger(Logger):
    """구조화된 로그 (JSON 형식)"""
    
    def __init__(self, *args, **kwargs):
        """내부 헬퍼 메서드"""
        super().__init__(*args, **kwargs)
        self.metadata = {}
        
    def set_metadata(self, **metadata):
        """메타데이터 설정"""
        self.metadata.update(metadata)
        
    def _log_structured(self, level: str, message: str, **data):
        """구조화된 로그 출력"""
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': level,
            'logger': self.name,
            'message': message,
            **self.metadata,
            **data
        }
        
        # JSON 형식으로 로그
        json_handler = None
        for handler in self.logger.handlers:
            if isinstance(handler, RotatingFileHandler):
                json_handler = handler
                break
                
        if json_handler:
            # 임시로 포맷터 변경
            original_formatter = json_handler.formatter
            json_handler.setFormatter(logging.Formatter('%(message)s'))
            
            # 로그 출력
            getattr(self.logger, level.lower())(json.dumps(log_entry))
            
            # 원래 포맷터로 복원
            json_handler.setFormatter(original_formatter)
        else:
            getattr(self.logger, level.lower())(json.dumps(log_entry))
            
    def debug(self, message: str, **data):
        """debug 함수"""
        self._log_structured('DEBUG', message, **data)
        
    def info(self, message: str, **data):
        """info 함수"""
        self._log_structured('INFO', message, **data)
        
    def warning(self, message: str, **data):
        """warning 함수"""
        self._log_structured('WARNING', message, **data)
        
    def error(self, message: str, **data):
        """error 함수"""
        self._log_structured('ERROR', message, **data)
        
    def critical(self, message: str, **data):
        """critical 함수"""
        self._log_structured('CRITICAL', message, **data)


class ExperimentLogger:
    """실험 로거 (ML 실험 추적)"""
    
    def __init__(self, 
        """내부 헬퍼 메서드"""
                 experiment_name: str,
                 log_dir: Optional[Union[str, Path]] = None):
        self.experiment_name = experiment_name
        self.start_time = datetime.now()
        
        # 로그 디렉토리 설정
        if log_dir:
            self.log_dir = Path(log_dir)
        else:
            self.log_dir = Path('./experiments') / experiment_name / self.start_time.strftime('%Y%m%d_%H%M%S')
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 로거 생성
        self.logger = StructuredLogger(
            f'experiment_{experiment_name}',
            log_dir=self.log_dir
        )
        
        # 메트릭 기록
        self.metrics_file = self.log_dir / 'metrics.json'
        self.metrics = []
        
        # 설정 저장
        self.config_file = self.log_dir / 'config.json'
        
    def log_config(self, config: Dict[str, Any]):
        """실험 설정 로그"""
        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=2)
        self.logger.info("Experiment config saved", config=config)
        
    def log_metrics(self, epoch: int, metrics: Dict[str, float], phase: str = 'train'):
        """메트릭 로그"""
        entry = {
            'epoch': epoch,
            'phase': phase,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        }
        
        self.metrics.append(entry)
        
        # 파일에 저장
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
            
        # 로거에도 기록
        self.logger.info(f"Metrics for epoch {epoch} ({phase})", **metrics)
        
    def log_model(self, model_path: Path, epoch: int, is_best: bool = False):
        """모델 저장 로그"""
        self.logger.info(
            "Model saved",
            model_path=str(model_path),
            epoch=epoch,
            is_best=is_best
        )
        
    def log_summary(self):
        """실험 요약 로그"""
        duration = datetime.now() - self.start_time
        
        # 최고 메트릭 찾기
        best_metrics = {}
        for entry in self.metrics:
            for metric_name, value in entry['metrics'].items():
                if metric_name not in best_metrics:
                    best_metrics[metric_name] = {
                        'value': value,
                        'epoch': entry['epoch'],
                        'phase': entry['phase']
                    }
                else:
                    # loss는 작을수록, 다른 메트릭은 클수록 좋다고 가정
                    if 'loss' in metric_name:
                        if value < best_metrics[metric_name]['value']:
                            best_metrics[metric_name] = {
                                'value': value,
                                'epoch': entry['epoch'],
                                'phase': entry['phase']
                            }
                    else:
                        if value > best_metrics[metric_name]['value']:
                            best_metrics[metric_name] = {
                                'value': value,
                                'epoch': entry['epoch'],
                                'phase': entry['phase']
                            }
                            
        summary = {
            'experiment_name': self.experiment_name,
            'duration': str(duration),
            'total_epochs': len(set(entry['epoch'] for entry in self.metrics)),
            'best_metrics': best_metrics
        }
        
        # 요약 파일 저장
        summary_file = self.log_dir / 'summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
            
        self.logger.info("Experiment completed", **summary)
        
        return summary


# 전역 로거 인스턴스
_loggers = {}

def get_logger(name: str = 'trade', **kwargs) -> Logger:
    """로거 인스턴스 가져오기"""
    if name not in _loggers:
        _loggers[name] = Logger(name, **kwargs)
    return _loggers[name]