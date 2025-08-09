#!/usr/bin/env python3
"""
FastAPI 모델 서빙 시스템 통합 테스트
"""

import requests
import json
import time
import sys
from typing import Dict, List

def test_endpoint(name: str, method: str, url: str, data: dict = None, expected_status: int = 200) -> Dict:
    """개별 엔드포인트 테스트"""
    try:
        if method.upper() == 'GET':
            response = requests.get(url, timeout=10)
        elif method.upper() == 'POST':
            response = requests.post(url, json=data, timeout=10)
        else:
            return {"name": name, "status": "FAILED", "error": f"Unsupported method: {method}"}
        
        success = response.status_code == expected_status
        
        return {
            "name": name,
            "status": "PASSED" if success else "FAILED",
            "status_code": response.status_code,
            "expected_code": expected_status,
            "response_size": len(response.content),
            "response_time": response.elapsed.total_seconds(),
            "error": None if success else response.text[:200]
        }
    except Exception as e:
        return {
            "name": name,
            "status": "ERROR",
            "error": str(e)
        }

def run_tests() -> List[Dict]:
    """모든 테스트 실행"""
    
    base_url = "http://localhost:8090"
    
    tests = [
        {
            "name": "Health Check",
            "method": "GET",
            "url": f"{base_url}/health",
            "expected_status": 200
        },
        {
            "name": "Models List",
            "method": "GET", 
            "url": f"{base_url}/models",
            "expected_status": 200
        },
        {
            "name": "Metrics",
            "method": "GET",
            "url": f"{base_url}/metrics", 
            "expected_status": 200
        },
        {
            "name": "Prediction (Expected to Fail - No Models)",
            "method": "POST",
            "url": f"{base_url}/predict",
            "data": {"symbol": "AAPL", "prediction_horizon": 5},
            "expected_status": 500  # 모델이 없으므로 실패 예상
        },
        {
            "name": "Load Model (Expected to Fail - No Models in Registry)",
            "method": "POST", 
            "url": f"{base_url}/models/load?model_name=TestModel&version=latest",
            "expected_status": 500  # MLflow에 모델이 없으므로 실패 예상
        }
    ]
    
    print("🧪 FastAPI 모델 서빙 시스템 테스트 시작...")
    print("=" * 60)
    
    results = []
    
    for test in tests:
        print(f"Testing: {test['name']}...", end=" ")
        result = test_endpoint(
            name=test['name'],
            method=test['method'],
            url=test['url'],
            data=test.get('data'),
            expected_status=test['expected_status']
        )
        results.append(result)
        
        if result['status'] == 'PASSED':
            print("✅ PASSED")
        elif result['status'] == 'FAILED':
            print(f"❌ FAILED ({result['status_code']} != {result['expected_code']})")
        else:
            print(f"⚠️  ERROR: {result['error']}")
    
    return results

def check_service_connectivity() -> List[Dict]:
    """서비스 연결성 테스트"""
    
    services = [
        {"name": "FastAPI Model Serving", "url": "http://localhost:8090/health"},
        {"name": "MLflow", "url": "http://localhost:5000/health"},
        {"name": "Redis", "url": "redis://localhost:6379", "type": "redis"},
        {"name": "PostgreSQL", "url": "postgresql://localhost:5432", "type": "db"}
    ]
    
    print("\n🔗 서비스 연결성 테스트...")
    print("=" * 60)
    
    results = []
    
    for service in services:
        print(f"Testing: {service['name']}...", end=" ")
        
        try:
            if service.get('type') == 'redis':
                import redis
                r = redis.from_url("redis://localhost:6379")
                r.ping()
                result = {"name": service['name'], "status": "CONNECTED"}
                print("✅ CONNECTED")
            elif service.get('type') == 'db':
                import psycopg2
                conn = psycopg2.connect(
                    host='localhost',
                    port=5432,
                    user='mlops',
                    password='mlops123',
                    database='mlops'
                )
                conn.close()
                result = {"name": service['name'], "status": "CONNECTED"}
                print("✅ CONNECTED")
            else:
                response = requests.get(service['url'], timeout=5)
                if response.status_code == 200:
                    result = {"name": service['name'], "status": "CONNECTED"}
                    print("✅ CONNECTED")
                else:
                    result = {"name": service['name'], "status": "FAILED", "error": f"HTTP {response.status_code}"}
                    print(f"❌ FAILED ({response.status_code})")
        except Exception as e:
            result = {"name": service['name'], "status": "ERROR", "error": str(e)}
            print(f"⚠️  ERROR: {str(e)}")
        
        results.append(result)
    
    return results

def generate_report(api_tests: List[Dict], service_tests: List[Dict]) -> Dict:
    """테스트 결과 보고서 생성"""
    
    total_tests = len(api_tests) + len(service_tests)
    
    api_passed = len([t for t in api_tests if t['status'] == 'PASSED'])
    api_failed = len([t for t in api_tests if t['status'] == 'FAILED']) 
    api_errors = len([t for t in api_tests if t['status'] == 'ERROR'])
    
    service_connected = len([s for s in service_tests if s['status'] == 'CONNECTED'])
    service_failed = len([s for s in service_tests if s['status'] in ['FAILED', 'ERROR']])
    
    report = {
        "summary": {
            "total_tests": total_tests,
            "api_tests": {
                "total": len(api_tests),
                "passed": api_passed,
                "failed": api_failed,
                "errors": api_errors,
                "success_rate": f"{(api_passed / len(api_tests) * 100):.1f}%" if api_tests else "0%"
            },
            "service_connectivity": {
                "total": len(service_tests),
                "connected": service_connected,
                "failed": service_failed,
                "success_rate": f"{(service_connected / len(service_tests) * 100):.1f}%" if service_tests else "0%"
            }
        },
        "api_results": api_tests,
        "service_results": service_tests,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    return report

def main():
    """메인 테스트 실행"""
    
    print("🚀 FastAPI 모델 서빙 시스템 전체 검증")
    print("=" * 60)
    
    # API 테스트 실행
    api_results = run_tests()
    
    # 서비스 연결성 테스트 실행  
    service_results = check_service_connectivity()
    
    # 보고서 생성
    report = generate_report(api_results, service_results)
    
    # 결과 출력
    print("\n📊 테스트 결과 요약")
    print("=" * 60)
    print(f"API 테스트: {report['summary']['api_tests']['passed']}/{report['summary']['api_tests']['total']} 통과 ({report['summary']['api_tests']['success_rate']})")
    print(f"서비스 연결: {report['summary']['service_connectivity']['connected']}/{report['summary']['service_connectivity']['total']} 성공 ({report['summary']['service_connectivity']['success_rate']})")
    
    # JSON 보고서 저장
    with open('/home/freeksj/Workspace_Data/trade/fastapi_test_results.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n📝 상세 보고서 저장: fastapi_test_results.json")
    
    # 전체 성공률 계산
    total_success = report['summary']['api_tests']['passed'] + report['summary']['service_connectivity']['connected']
    total_tests = report['summary']['api_tests']['total'] + report['summary']['service_connectivity']['total']
    overall_rate = (total_success / total_tests * 100) if total_tests > 0 else 0
    
    print(f"🎯 전체 성공률: {overall_rate:.1f}%")
    
    if overall_rate >= 80:
        print("✅ 시스템 상태: 양호")
        return 0
    elif overall_rate >= 60:
        print("⚠️  시스템 상태: 주의")
        return 1
    else:
        print("❌ 시스템 상태: 불량")
        return 2

if __name__ == "__main__":
    sys.exit(main())