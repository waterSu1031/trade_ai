#!/bin/bash

# =====================================================
# DD Trading System - 통합 중지 스크립트
# Version: 1.0
# Description: DD Trading 시스템 안전한 종료 스크립트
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
echo "║       DD Trading System - Shutdown Script             ║"
echo "║              안전한 시스템 종료 프로세스                 ║"
echo "╚══════════════════════════════════════════════════════╝"
echo -e "${NC}"
echo -e "${YELLOW}🛑 환경: ${ENVIRONMENT}${NC}\n"

# Docker Compose 파일 선택
if [ "$ENVIRONMENT" = "prd" ] || [ "$ENVIRONMENT" = "production" ]; then
    COMPOSE_FILE="docker-compose.prd.yml"
    echo -e "${YELLOW}운영 환경 서비스를 중지합니다${NC}"
else
    COMPOSE_FILE="docker-compose.dev.yml"
    echo -e "${YELLOW}개발 환경 서비스를 중지합니다${NC}"
fi

# 함수: 상태 체크
check_status() {
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓${NC} $1"
    else
        echo -e "${RED}✗${NC} $1"
    fi
}

# 1. 현재 실행 중인 서비스 확인
echo -e "\n${YELLOW}[1/4] 실행 중인 서비스 확인${NC}"
echo "----------------------------------------"
docker-compose -f $COMPOSE_FILE ps

# 2. 서비스 정상 종료
echo -e "\n${YELLOW}[2/4] 서비스 종료 시작${NC}"
echo "----------------------------------------"

# 운영 환경일 경우 추가 서비스 중지
if [ "$COMPOSE_FILE" = "docker-compose.prd.yml" ]; then
    echo "⏹️  API Gateway & Nginx 종료..."
    docker-compose -f $COMPOSE_FILE stop api-gateway nginx 2>/dev/null || true
    check_status "API Gateway & Nginx 종료"

    echo "⏹️  Model Serving & Jupyter 종료..."
    docker-compose -f $COMPOSE_FILE stop model-serving jupyter 2>/dev/null || true
    check_status "Model Serving & Jupyter 종료"

    echo "⏹️  Airflow 서비스 종료..."
    docker-compose -f $COMPOSE_FILE stop airflow-scheduler airflow-webserver 2>/dev/null || true
    check_status "Airflow 종료"
fi

echo "⏹️  DDflow 종료..."
docker-compose -f $COMPOSE_FILE stop ddflow 2>/dev/null || true
check_status "DDflow 종료"

echo "⏹️  데이터베이스 및 캐시 종료..."
docker-compose -f $COMPOSE_FILE stop redis postgres 2>/dev/null || true
check_status "PostgreSQL & Redis 종료"

# 3. 컨테이너 제거 옵션
echo -e "\n${YELLOW}[3/4] 컨테이너 정리${NC}"
echo "----------------------------------------"
read -p "컨테이너를 제거하시겠습니까? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    docker-compose -f $COMPOSE_FILE down
    check_status "컨테이너 제거 완료"
    
    # 볼륨 제거 옵션
    read -p "데이터 볼륨도 제거하시겠습니까? (영구 삭제됨) (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        docker-compose -f $COMPOSE_FILE down --volumes
        check_status "볼륨 제거 완료"
    fi
else
    echo "⏸️  컨테이너 유지 (재시작 가능)"
fi

# 4. 최종 상태 확인
echo -e "\n${YELLOW}[4/4] 최종 상태 확인${NC}"
echo "----------------------------------------"
docker-compose -f $COMPOSE_FILE ps

echo -e "\n${GREEN}═══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}✨ DD Trading System 종료 완료!${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════${NC}"

echo -e "\n💡 다음 명령어:"
echo "----------------------------------------"
echo -e "${YELLOW}재시작:${NC} ./start-all.sh $ENVIRONMENT"
echo -e "${YELLOW}상태확인:${NC} docker-compose -f $COMPOSE_FILE ps"
echo -e "${YELLOW}로그확인:${NC} docker-compose -f $COMPOSE_FILE logs"
echo -e "${YELLOW}완전정리:${NC} docker-compose -f $COMPOSE_FILE down --volumes --remove-orphans"

echo -e "\n${GREEN}시스템이 안전하게 종료되었습니다.${NC}"