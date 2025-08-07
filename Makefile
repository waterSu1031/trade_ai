# Makefile for ML Pipeline

.PHONY: help build up down logs clean test

help:
	@echo "Available commands:"
	@echo "  make build    - Build all Docker images"
	@echo "  make up       - Start all services"
	@echo "  make down     - Stop all services"
	@echo "  make logs     - Show logs"
	@echo "  make clean    - Clean up volumes and containers"
	@echo "  make test     - Run tests"
	@echo "  make gpu-test - Test GPU availability"

# Build Docker images
build:
	docker-compose build

# Start services
up:
	docker-compose up -d
	@echo "Services started:"
	@echo "  MLflow UI: http://localhost:5000"
	@echo "  Airflow UI: http://localhost:8080 (admin/admin)"
	@echo "  Jupyter: http://localhost:8888 (token: mlops2024)"

# Stop services
down:
	docker-compose down

# Show logs
logs:
	docker-compose logs -f

# Clean up
clean:
	docker-compose down -v
	rm -rf mlops/airflow/logs/*
	rm -rf data/processed/*
	rm -rf models/*
	rm -rf logs/*

# Run tests
test:
	@echo "Checking Docker..."
	@docker --version
	@docker-compose --version
	@echo "\nChecking services status..."
	@docker-compose ps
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
	mkdir -p mlops/airflow/logs
	chmod -R 777 mlops/airflow/logs

# Development environment
dev:
	docker-compose up -d postgres redis mlflow jupyter
	@echo "Development services started:"
	@echo "  MLflow UI: http://localhost:5000"
	@echo "  Jupyter: http://localhost:8888 (token: mlops2024)"

# Production environment
prod:
	docker-compose up -d
	docker-compose logs -f