# Makefile for DD Trading System - Environment-specific commands

.PHONY: help build-dev build-prd up-dev up-prd down-dev down-prd logs-dev logs-prd clean test

# Default environment
ENV ?= dev
COMPOSE_FILE_DEV = docker-compose.dev.yml
COMPOSE_FILE_PRD = docker-compose.prd.yml

help:
	@echo "DD Trading System - Available commands:"
	@echo ""
	@echo "Development Environment:"
	@echo "  make build-dev    - Build development images"
	@echo "  make up-dev       - Start development services (default)"
	@echo "  make down-dev     - Stop development services"
	@echo "  make logs-dev     - Show development logs"
	@echo ""
	@echo "Production Environment:"
	@echo "  make build-prd    - Build production images"
	@echo "  make up-prd       - Start production services"
	@echo "  make down-prd     - Stop production services"
	@echo "  make logs-prd     - Show production logs"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean        - Clean up volumes and containers"
	@echo "  make test         - Run system tests"
	@echo "  make gpu-test     - Test GPU availability"

# Development Environment Commands
build-dev:
	docker-compose -f $(COMPOSE_FILE_DEV) build

up-dev:
	docker-compose -f $(COMPOSE_FILE_DEV) up -d
	@echo "Development services started:"
	@echo "  DDflow UI: http://localhost:25000"
	@echo "  PostgreSQL: localhost:25432"
	@echo "  Redis: localhost:26379"

down-dev:
	docker-compose -f $(COMPOSE_FILE_DEV) down

logs-dev:
	docker-compose -f $(COMPOSE_FILE_DEV) logs -f

# Production Environment Commands
build-prd:
	docker-compose -f $(COMPOSE_FILE_PRD) build

up-prd:
	docker-compose -f $(COMPOSE_FILE_PRD) up -d
	@echo "Production services started:"
	@echo "  DDflow UI: http://localhost:25000"
	@echo "  Airflow UI: http://localhost:28080 (ddadmin/ddadmin2024)"
	@echo "  Jupyter: http://localhost:28888 (token: ddtrading2024)"
	@echo "  Model Serving: http://localhost:28090"
	@echo "  API Gateway: http://localhost:28000"

down-prd:
	docker-compose -f $(COMPOSE_FILE_PRD) down

logs-prd:
	docker-compose -f $(COMPOSE_FILE_PRD) logs -f

# Legacy commands (default to development)
build: build-dev
up: up-dev
down: down-dev
logs: logs-dev

# Clean up
clean:
	@echo "Cleaning up both environments..."
	docker-compose -f $(COMPOSE_FILE_DEV) down -v --remove-orphans 2>/dev/null || true
	docker-compose -f $(COMPOSE_FILE_PRD) down -v --remove-orphans 2>/dev/null || true
	rm -rf ddops/airflow/logs/* 2>/dev/null || true
	rm -rf data/processed/* 2>/dev/null || true
	rm -rf models/* 2>/dev/null || true
	rm -rf logs/* 2>/dev/null || true
	@echo "Cleanup completed!"

# Run tests
test:
	@echo "DD Trading System - Health Check"
	@echo "Checking Docker..."
	@docker --version
	@docker-compose --version
	@echo "\nChecking development services status..."
	@docker-compose -f $(COMPOSE_FILE_DEV) ps 2>/dev/null || echo "Development services not running"
	@echo "\nChecking production services status..."
	@docker-compose -f $(COMPOSE_FILE_PRD) ps 2>/dev/null || echo "Production services not running"
	@echo "\nChecking GPU..."
	@nvidia-smi 2>/dev/null || echo "GPU not available or nvidia-smi not installed"

# Test GPU in Docker
gpu-test:
	@docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# Initialize directories
init:
	mkdir -p data/{raw,processed,features}
	mkdir -p models
	mkdir -p logs
	mkdir -p notebooks
	mkdir -p ddops/airflow/logs
	mkdir -p ddops/airflow/dags
	mkdir -p ddops/airflow/plugins
	chmod -R 777 ddops/airflow/logs 2>/dev/null || true
	@echo "Directory structure initialized!"

# Quick start commands
dev: up-dev
prod: up-prd