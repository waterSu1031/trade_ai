#!/bin/bash

# =====================================================
# DD Trading System - 통합 시작 스크립트
# Version: 1.0
# Description: DD Trading 시스템 원클릭 시작 스크립트
# =====================================================

set -e

# 환경 선택 (기본값: dev)
ENVIRONMENT=${1:-dev}

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 로고 출력
echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════╗"
echo "║       DD Trading System - Data-Driven Trading AI      ║"
echo "║              PatchTST 기반 자동 트레이딩 시스템         ║"
echo "╚══════════════════════════════════════════════════════╝"
echo -e "${NC}"
echo -e "${YELLOW}🚀 환경: ${ENVIRONMENT}${NC}\n"

# Docker Compose 파일 선택
if [ "$ENVIRONMENT" = "prd" ] || [ "$ENVIRONMENT" = "production" ]; then
    COMPOSE_FILE="docker-compose.prd.yml"
    echo -e "${YELLOW}운영 환경으로 시작합니다${NC}"
else
    COMPOSE_FILE="docker-compose.dev.yml"
    echo -e "${YELLOW}개발 환경으로 시작합니다${NC}"
fi

# 함수: 상태 체크
check_status() {
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓${NC} $1"
    else
        echo -e "${RED}✗${NC} $1"
        exit 1
    fi
}

# 함수: 서비스 대기
wait_for_service() {
    local service=$1
    local url=$2
    local max_attempts=30
    local attempt=1
    
    echo -n "⏳ $service 시작 대기중"
    while [ $attempt -le $max_attempts ]; do
        if curl -s -f "$url" > /dev/null 2>&1; then
            echo -e " ${GREEN}✓${NC}"
            return 0
        fi
        echo -n "."
        sleep 2
        attempt=$((attempt + 1))
    done
    echo -e " ${RED}✗${NC}"
    return 1
}

# 1. Docker 환경 체크
echo -e "\n${YELLOW}[1/6] Docker 환경 확인${NC}"
echo "----------------------------------------"
docker --version > /dev/null 2>&1
check_status "Docker 설치 확인"

docker-compose --version > /dev/null 2>&1
check_status "Docker Compose 설치 확인"

# 2. 기존 컨테이너 정리
echo -e "\n${YELLOW}[2/6] 기존 환경 정리${NC}"
echo "----------------------------------------"
read -p "기존 컨테이너를 정리하시겠습니까? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    docker-compose -f $COMPOSE_FILE down --volumes --remove-orphans > /dev/null 2>&1
    check_status "기존 컨테이너 정리 완료"
else
    echo "⏭️  기존 컨테이너 유지"
fi

# 3. 필요한 디렉토리 생성
echo -e "\n${YELLOW}[3/6] 디렉토리 구조 생성${NC}"
echo "----------------------------------------"
mkdir -p data/{raw,processed,features} 2>/dev/null || true
mkdir -p models 2>/dev/null || true
mkdir -p logs 2>/dev/null || true
mkdir -p notebooks 2>/dev/null || true
mkdir -p ddops/airflow/logs 2>/dev/null || true
mkdir -p ddops/airflow/dags 2>/dev/null || true
mkdir -p ddops/airflow/plugins 2>/dev/null || true
chmod -R 777 ddops/airflow/logs 2>/dev/null || true
check_status "필수 디렉토리 생성 완료"

# 4. Docker 이미지 빌드
echo -e "\n${YELLOW}[4/6] Docker 이미지 빌드${NC}"
echo "----------------------------------------"
read -p "Docker 이미지를 재빌드하시겠습니까? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🔨 이미지 빌드 중... (5-10분 소요)"
    docker-compose -f $COMPOSE_FILE build --parallel > /dev/null 2>&1
    check_status "Docker 이미지 빌드 완료"
else
    echo "⏭️  기존 이미지 사용"
fi

# 5. 서비스 시작
echo -e "\n${YELLOW}[5/6] DD Trading 서비스 시작${NC}"
echo "----------------------------------------"

# 핵심 서비스부터 시작
echo "🚀 데이터베이스 및 캐시 시작..."
docker-compose -f $COMPOSE_FILE up -d postgres redis > /dev/null 2>&1
check_status "PostgreSQL & Redis 시작"
sleep 5

echo "🚀 DDflow 서버 시작..."
docker-compose -f $COMPOSE_FILE up -d ddflow > /dev/null 2>&1
check_status "DDflow 서버 시작"
wait_for_service "DDflow" "http://localhost:25000/health"

echo "🚀 Airflow 초기화..."
if [ "$COMPOSE_FILE" = "docker-compose.prd.yml" ]; then
    docker-compose -f $COMPOSE_FILE up airflow-init > /dev/null 2>&1
fi
check_status "Airflow 데이터베이스 초기화"

echo "🚀 Airflow 서비스 시작..."
if [ "$COMPOSE_FILE" = "docker-compose.prd.yml" ]; then
    docker-compose -f $COMPOSE_FILE up -d airflow-webserver airflow-scheduler > /dev/null 2>&1
fi
check_status "Airflow 웹서버 & 스케줄러 시작"

echo "🚀 모델 서빙 & Jupyter 시작..."
if [ "$COMPOSE_FILE" = "docker-compose.prd.yml" ]; then
    docker-compose -f $COMPOSE_FILE up -d model-serving jupyter api-gateway nginx > /dev/null 2>&1
fi
check_status "모델 서빙, Jupyter, API Gateway 시작"

# 6. 서비스 상태 확인
echo -e "\n${YELLOW}[6/6] 서비스 상태 확인${NC}"
echo "----------------------------------------"

# 각 서비스 헬스체크
wait_for_service "DDflow" "http://localhost:25000/health"
wait_for_service "Airflow" "http://localhost:28080/health"
wait_for_service "Jupyter" "http://localhost:28888/lab"
wait_for_service "Model Serving" "http://localhost:28090/health"
wait_for_service "API Gateway" "http://localhost:28000/health"

# 최종 상태 출력
echo -e "\n${GREEN}═══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}✨ DD Trading System 시작 완료!${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════${NC}"

echo -e "\n📌 서비스 접속 정보:"
echo "----------------------------------------"
echo -e "🔬 ${BLUE}DDflow UI${NC}:        http://localhost:25000"
echo -e "🔄 ${BLUE}Airflow UI${NC}:       http://localhost:28080"
echo -e "   └─ 계정: ddadmin / ddadmin2024"
echo -e "📓 ${BLUE}Jupyter Lab${NC}:      http://localhost:28888"
echo -e "   └─ 토큰: ddtrading2024"
echo -e "🤖 ${BLUE}Model Serving${NC}:    http://localhost:28090"
echo -e "🌐 ${BLUE}API Gateway${NC}:      http://localhost:28000"

echo -e "\n📊 시스템 상태:"
echo "----------------------------------------"
docker-compose -f $COMPOSE_FILE ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}"

echo -e "\n💡 다음 단계:"
echo "----------------------------------------"
echo "1. DDflow UI에서 실험 추적 확인"
echo "2. Jupyter Lab에서 모델 개발 및 테스트"
echo "3. Airflow UI에서 파이프라인 관리"
echo "4. 로그 확인: docker-compose logs -f"
echo ""
echo -e "${YELLOW}시스템 중지: ${NC}docker-compose -f $COMPOSE_FILE down"
echo -e "${YELLOW}전체 정리: ${NC}docker-compose -f $COMPOSE_FILE down --volumes --remove-orphans"

echo -e "\n${GREEN}Happy Trading! 📈${NC}"