#!/usr/bin/env python
"""
자동 스케일링 및 리소스 최적화
"""

import os
import time
import logging
import subprocess
import requests
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import threading

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ServiceMetrics:
    """서비스 메트릭스 데이터"""
    service_name: str
    cpu_usage: float
    memory_usage: float
    request_count: int
    response_time: float
    error_rate: float
    timestamp: datetime


@dataclass
class ScalingRule:
    """스케일링 규칙"""
    service_name: str
    min_instances: int
    max_instances: int
    scale_up_threshold: float
    scale_down_threshold: float
    cooldown_period: int  # seconds
    metric_type: str  # 'cpu', 'memory', 'requests', 'response_time'


class AutoScaler:
    """자동 스케일링 관리자"""
    
    def __init__(self, config_file: str = "mlops/optimization/scaling_config.json"):
        """내부 헬퍼 메서드"""
        self.config_file = config_file
        self.scaling_rules = self._load_scaling_rules()
        self.last_scaling_action = {}
        self.metrics_history = {}
        
    def _load_scaling_rules(self) -> List[ScalingRule]:
        """스케일링 규칙 로드"""
        default_rules = [
            ScalingRule(
                service_name="serving-gateway",
                min_instances=1,
                max_instances=5,
                scale_up_threshold=70.0,  # CPU 70%
                scale_down_threshold=30.0,  # CPU 30%
                cooldown_period=300,  # 5분
                metric_type="cpu"
            ),
            ScalingRule(
                service_name="torchserve", 
                min_instances=1,
                max_instances=3,
                scale_up_threshold=80.0,  # CPU 80%
                scale_down_threshold=40.0,  # CPU 40%
                cooldown_period=600,  # 10분
                metric_type="cpu"
            ),
            ScalingRule(
                service_name="airflow-worker",
                min_instances=1,
                max_instances=4,
                scale_up_threshold=5.0,  # 5 requests/sec
                scale_down_threshold=1.0,  # 1 request/sec
                cooldown_period=180,  # 3분
                metric_type="requests"
            )
        ]
        
        # 설정 파일이 있으면 로드
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config_data = json.load(f)
                    
                rules = []
                for rule_data in config_data.get('scaling_rules', []):
                    rule = ScalingRule(**rule_data)
                    rules.append(rule)
                    
                if rules:
                    return rules
            except Exception as e:
                logger.error(f"Failed to load scaling config: {e}")
        
        return default_rules
    
    def get_service_metrics(self, service_name: str) -> Optional[ServiceMetrics]:
        """서비스 메트릭스 수집"""
        try:
            # Prometheus에서 메트릭스 쿼리
            prometheus_url = "http://localhost:9090"
            
            queries = {
                'cpu': f'rate(container_cpu_usage_seconds_total{{name=~".*{service_name}.*"}}[5m]) * 100',
                'memory': f'container_memory_usage_bytes{{name=~".*{service_name}.*"}} / container_spec_memory_limit_bytes * 100',
                'requests': f'rate(http_requests_total{{job="{service_name}"}}[5m])',
                'response_time': f'histogram_quantile(0.95, rate(http_request_duration_seconds_bucket{{job="{service_name}"}}[5m]))',
                'errors': f'rate(http_requests_total{{job="{service_name}",status=~"5.."}}[5m])'
            }
            
            metrics_data = {}
            
            for metric_name, query in queries.items():
                response = requests.get(
                    f"{prometheus_url}/api/v1/query",
                    params={'query': query},
                    timeout=10
                )
                
                if response.status_code == 200:
                    data = response.json()
                    if data['data']['result']:
                        value = float(data['data']['result'][0]['value'][1])
                        metrics_data[metric_name] = value
                    else:
                        metrics_data[metric_name] = 0.0
                else:
                    logger.warning(f"Failed to get {metric_name} for {service_name}")
                    metrics_data[metric_name] = 0.0
            
            return ServiceMetrics(
                service_name=service_name,
                cpu_usage=metrics_data.get('cpu', 0.0),
                memory_usage=metrics_data.get('memory', 0.0),
                request_count=int(metrics_data.get('requests', 0.0)),
                response_time=metrics_data.get('response_time', 0.0),
                error_rate=metrics_data.get('errors', 0.0),
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Failed to get metrics for {service_name}: {e}")
            return None
    
    def should_scale(self, rule: ScalingRule, metrics: ServiceMetrics, current_instances: int) -> str:
        """스케일링 필요성 판단"""
        
        # 쿨다운 기간 확인
        last_action_time = self.last_scaling_action.get(rule.service_name)
        if last_action_time:
            time_since_last = (datetime.now() - last_action_time).total_seconds()
            if time_since_last < rule.cooldown_period:
                return "cooldown"
        
        # 메트릭에 따른 판단
        if rule.metric_type == "cpu":
            current_value = metrics.cpu_usage
        elif rule.metric_type == "memory":
            current_value = metrics.memory_usage
        elif rule.metric_type == "requests":
            current_value = metrics.request_count
        elif rule.metric_type == "response_time":
            current_value = metrics.response_time
        else:
            return "none"
        
        # 스케일 업 조건
        if (current_value > rule.scale_up_threshold and 
            current_instances < rule.max_instances):
            return "scale_up"
        
        # 스케일 다운 조건
        elif (current_value < rule.scale_down_threshold and 
              current_instances > rule.min_instances):
            return "scale_down"
        
        return "none"
    
    def get_current_instances(self, service_name: str) -> int:
        """현재 인스턴스 수 조회"""
        try:
            # Docker Compose 스케일 확인
            cmd = ["docker-compose", "ps", "--services", "--filter", f"name={service_name}"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                # 실행 중인 컨테이너 수 계산
                cmd = ["docker", "ps", "--filter", f"name={service_name}", "--format", "table {{.Names}}"]
                result = subprocess.run(cmd, capture_output=True, text=True)
                
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    return max(len(lines) - 1, 0)  # 헤더 제외
            
            return 1  # 기본값
            
        except Exception as e:
            logger.error(f"Failed to get instance count for {service_name}: {e}")
            return 1
    
    def scale_service(self, service_name: str, target_instances: int) -> bool:
        """서비스 스케일링 실행"""
        try:
            logger.info(f"Scaling {service_name} to {target_instances} instances")
            
            # Docker Compose 스케일링
            cmd = ["docker-compose", "up", "-d", "--scale", f"{service_name}={target_instances}", service_name]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                self.last_scaling_action[service_name] = datetime.now()
                logger.info(f"Successfully scaled {service_name} to {target_instances}")
                return True
            else:
                logger.error(f"Failed to scale {service_name}: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Error scaling {service_name}: {e}")
            return False
    
    def optimize_resources(self):
        """리소스 최적화 실행"""
        logger.info("Starting resource optimization cycle...")
        
        for rule in self.scaling_rules:
            try:
                # 메트릭스 수집
                metrics = self.get_service_metrics(rule.service_name)
                if not metrics:
                    continue
                
                # 메트릭스 히스토리 저장
                if rule.service_name not in self.metrics_history:
                    self.metrics_history[rule.service_name] = []
                
                self.metrics_history[rule.service_name].append(metrics)
                
                # 최근 10분 데이터만 유지
                cutoff_time = datetime.now() - timedelta(minutes=10)
                self.metrics_history[rule.service_name] = [
                    m for m in self.metrics_history[rule.service_name] 
                    if m.timestamp > cutoff_time
                ]
                
                # 현재 인스턴스 수 확인
                current_instances = self.get_current_instances(rule.service_name)
                
                # 스케일링 필요성 판단
                scaling_decision = self.should_scale(rule, metrics, current_instances)
                
                if scaling_decision == "scale_up":
                    target_instances = min(current_instances + 1, rule.max_instances)
                    self.scale_service(rule.service_name, target_instances)
                    
                elif scaling_decision == "scale_down":
                    target_instances = max(current_instances - 1, rule.min_instances)
                    self.scale_service(rule.service_name, target_instances)
                    
                elif scaling_decision == "cooldown":
                    logger.debug(f"Scaling cooldown active for {rule.service_name}")
                    
                # 로그 출력
                logger.info(
                    f"{rule.service_name}: "
                    f"CPU={metrics.cpu_usage:.1f}% "
                    f"MEM={metrics.memory_usage:.1f}% "
                    f"REQ={metrics.request_count} "
                    f"RT={metrics.response_time:.3f}s "
                    f"INST={current_instances}"
                )
                
            except Exception as e:
                logger.error(f"Error optimizing {rule.service_name}: {e}")
        
        logger.info("Resource optimization cycle completed")
    
    def generate_optimization_report(self) -> Dict[str, Any]:
        """최적화 리포트 생성"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'services': {},
            'recommendations': []
        }
        
        for service_name, history in self.metrics_history.items():
            if not history:
                continue
                
            latest = history[-1]
            avg_cpu = sum(m.cpu_usage for m in history) / len(history)
            avg_memory = sum(m.memory_usage for m in history) / len(history)
            avg_response_time = sum(m.response_time for m in history) / len(history)
            
            report['services'][service_name] = {
                'current_cpu': latest.cpu_usage,
                'current_memory': latest.memory_usage,
                'avg_cpu': avg_cpu,
                'avg_memory': avg_memory,
                'avg_response_time': avg_response_time,
                'current_instances': self.get_current_instances(service_name),
                'data_points': len(history)
            }
            
            # 권장사항 생성
            if avg_cpu > 80:
                report['recommendations'].append(
                    f"{service_name}: High CPU usage ({avg_cpu:.1f}%) - consider scaling up or optimizing"
                )
            elif avg_cpu < 20:
                report['recommendations'].append(
                    f"{service_name}: Low CPU usage ({avg_cpu:.1f}%) - consider scaling down"
                )
                
            if avg_memory > 85:
                report['recommendations'].append(
                    f"{service_name}: High memory usage ({avg_memory:.1f}%) - monitor for memory leaks"
                )
                
            if avg_response_time > 5.0:
                report['recommendations'].append(
                    f"{service_name}: High response time ({avg_response_time:.2f}s) - optimize performance"
                )
        
        return report
    
    def run_continuous_optimization(self, interval: int = 60):
        """연속적 최적화 실행"""
        logger.info(f"Starting continuous optimization with {interval}s interval")
        
        while True:
            try:
                self.optimize_resources()
                time.sleep(interval)
                
            except KeyboardInterrupt:
                logger.info("Stopping continuous optimization")
                break
            except Exception as e:
                logger.error(f"Error in continuous optimization: {e}")
                time.sleep(interval)


class PerformanceOptimizer:
    """성능 최적화"""
    
    def __init__(self):
        """내부 헬퍼 메서드"""
        self.optimization_history = []
        
    def analyze_model_performance(self) -> Dict[str, Any]:
        """모델 성능 분석"""
        try:
            # MLflow에서 최근 모델 성능 데이터 수집
            mlflow_url = "http://localhost:5000"
            
            # 최근 실험들의 성능 메트릭 조회
            experiments_response = requests.get(f"{mlflow_url}/api/2.0/mlflow/experiments/list")
            
            if experiments_response.status_code != 200:
                return {"error": "Failed to get experiments"}
            
            experiments = experiments_response.json().get('experiments', [])
            
            performance_data = {
                'model_metrics': {},
                'training_efficiency': {},
                'recommendations': []
            }
            
            for exp in experiments[:5]:  # 최근 5개 실험
                exp_id = exp['experiment_id']
                
                # 실험의 실행들 조회
                runs_response = requests.get(
                    f"{mlflow_url}/api/2.0/mlflow/runs/search",
                    json={'experiment_ids': [exp_id], 'max_results': 10}
                )
                
                if runs_response.status_code == 200:
                    runs_data = runs_response.json()
                    runs = runs_data.get('runs', [])
                    
                    for run in runs:
                        metrics = run.get('data', {}).get('metrics', {})
                        params = run.get('data', {}).get('params', {})
                        
                        run_id = run['info']['run_id']
                        
                        performance_data['model_metrics'][run_id] = {
                            'val_loss': metrics.get('val_loss', 0),
                            'train_loss': metrics.get('train_loss', 0),
                            'accuracy': metrics.get('accuracy', 0),
                            'training_time': metrics.get('training_time_seconds', 0),
                            'model_size': metrics.get('model_size_mb', 0),
                            'batch_size': params.get('batch_size', 32),
                            'learning_rate': params.get('learning_rate', 0.001)
                        }
            
            # 성능 개선 권장사항
            if performance_data['model_metrics']:
                avg_val_loss = sum(m['val_loss'] for m in performance_data['model_metrics'].values()) / len(performance_data['model_metrics'])
                avg_training_time = sum(m['training_time'] for m in performance_data['model_metrics'].values()) / len(performance_data['model_metrics'])
                
                if avg_val_loss > 0.1:
                    performance_data['recommendations'].append(
                        f"High validation loss ({avg_val_loss:.3f}) - consider hyperparameter tuning"
                    )
                    
                if avg_training_time > 3600:  # 1시간
                    performance_data['recommendations'].append(
                        f"Long training time ({avg_training_time/60:.1f}min) - optimize model architecture or use mixed precision"
                    )
            
            return performance_data
            
        except Exception as e:
            logger.error(f"Error analyzing model performance: {e}")
            return {"error": str(e)}
    
    def optimize_inference_performance(self) -> Dict[str, Any]:
        """추론 성능 최적화"""
        try:
            optimization_results = {
                'torchserve_optimizations': [],
                'gateway_optimizations': [],
                'recommendations': []
            }
            
            # TorchServe 설정 최적화 권장사항
            torchserve_response = requests.get("http://localhost:8081/models", timeout=5)
            
            if torchserve_response.status_code == 200:
                models_data = torchserve_response.json()
                
                for model in models_data.get('models', []):
                    model_name = model.get('modelName', '')
                    workers = model.get('workers', [])
                    
                    if len(workers) < 2:
                        optimization_results['torchserve_optimizations'].append(
                            f"Model {model_name}: Consider increasing workers for better throughput"
                        )
                    
                    # 배치 크기 최적화 권장
                    batch_size = model.get('batchSize', 1)
                    if batch_size == 1:
                        optimization_results['torchserve_optimizations'].append(
                            f"Model {model_name}: Enable batch inference for better efficiency"
                        )
            
            # API 게이트웨이 최적화
            gateway_health = requests.get("http://localhost:8000/health", timeout=5)
            if gateway_health.status_code == 200:
                health_data = gateway_health.json()
                
                if health_data.get('status') != 'healthy':
                    optimization_results['gateway_optimizations'].append(
                        "API Gateway health issues detected - check service dependencies"
                    )
            
            # 전반적 권장사항
            optimization_results['recommendations'].extend([
                "Enable response caching for repeated requests",
                "Implement request queuing for high load scenarios", 
                "Use connection pooling for database connections",
                "Enable compression for API responses",
                "Implement circuit breakers for external services"
            ])
            
            return optimization_results
            
        except Exception as e:
            logger.error(f"Error optimizing inference performance: {e}")
            return {"error": str(e)}


def main():
    """메인 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Auto Scaling and Optimization")
    parser.add_argument("--mode", choices=["scale", "optimize", "report"], default="report",
                       help="Operation mode")
    parser.add_argument("--continuous", action="store_true", 
                       help="Run continuous optimization")
    parser.add_argument("--interval", type=int, default=60,
                       help="Optimization interval in seconds")
    
    args = parser.parse_args()
    
    if args.mode == "scale":
        scaler = AutoScaler()
        
        if args.continuous:
            scaler.run_continuous_optimization(args.interval)
        else:
            scaler.optimize_resources()
            
    elif args.mode == "optimize":
        optimizer = PerformanceOptimizer()
        
        print("=== Model Performance Analysis ===")
        model_perf = optimizer.analyze_model_performance()
        print(json.dumps(model_perf, indent=2))
        
        print("\n=== Inference Performance Optimization ===")
        inference_opt = optimizer.optimize_inference_performance()
        print(json.dumps(inference_opt, indent=2))
        
    elif args.mode == "report":
        scaler = AutoScaler()
        optimizer = PerformanceOptimizer()
        
        # 리소스 현황 분석
        scaler.optimize_resources()
        resource_report = scaler.generate_optimization_report()
        
        # 성능 분석
        model_analysis = optimizer.analyze_model_performance()
        inference_analysis = optimizer.optimize_inference_performance()
        
        # 통합 리포트
        full_report = {
            'timestamp': datetime.now().isoformat(),
            'resource_optimization': resource_report,
            'model_performance': model_analysis,
            'inference_optimization': inference_analysis
        }
        
        # 리포트 저장
        report_file = f"optimization_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w') as f:
            json.dump(full_report, f, indent=2)
        
        print(f"Optimization report saved to: {report_file}")
        
        # 요약 출력
        print(f"\n=== OPTIMIZATION SUMMARY ===")
        print(f"Services monitored: {len(resource_report.get('services', {}))}")
        print(f"Total recommendations: {len(resource_report.get('recommendations', []))}")
        
        if resource_report.get('recommendations'):
            print("\nTop Recommendations:")
            for i, rec in enumerate(resource_report['recommendations'][:3], 1):
                print(f"{i}. {rec}")


if __name__ == "__main__":
    main()