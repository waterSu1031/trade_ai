-- =====================================================
-- DD Trading System Core Schema - Base Tables
-- Version: 1.0
-- Description: Data-Driven Trading AI System with PatchTST
-- =====================================================

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "timescaledb" CASCADE;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- =====================================================
-- 1. DDflow (Data-Driven Flow) Tables
-- =====================================================

-- DDflow experiments table
CREATE TABLE IF NOT EXISTS ddflow_experiments (
    experiment_id VARCHAR(32) PRIMARY KEY,
    name VARCHAR(256) NOT NULL,
    artifact_location TEXT,
    lifecycle_stage VARCHAR(32) DEFAULT 'active',
    creation_time BIGINT,
    last_update_time BIGINT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- DDflow runs table  
CREATE TABLE IF NOT EXISTS ddflow_runs (
    run_uuid VARCHAR(32) PRIMARY KEY,
    name VARCHAR(250),
    source_type VARCHAR(20),
    source_name VARCHAR(500),
    entry_point_name VARCHAR(50),
    user_id VARCHAR(256),
    status VARCHAR(9) DEFAULT 'SCHEDULED',
    start_time BIGINT,
    end_time BIGINT,
    source_version VARCHAR(50),
    lifecycle_stage VARCHAR(20) DEFAULT 'active',
    artifact_uri VARCHAR(200),
    experiment_id VARCHAR(32) REFERENCES ddflow_experiments(experiment_id),
    deleted_time BIGINT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- DDflow metrics table
CREATE TABLE IF NOT EXISTS ddflow_metrics (
    key VARCHAR(250) NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    timestamp BIGINT NOT NULL,
    run_uuid VARCHAR(32) REFERENCES ddflow_runs(run_uuid),
    step BIGINT DEFAULT 0,
    is_nan BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (key, timestamp, run_uuid, step)
);

-- DDflow params table
CREATE TABLE IF NOT EXISTS ddflow_params (
    key VARCHAR(250) NOT NULL,
    value VARCHAR(500) NOT NULL,
    run_uuid VARCHAR(32) REFERENCES ddflow_runs(run_uuid),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (key, run_uuid)
);

-- DDflow tags table
CREATE TABLE IF NOT EXISTS ddflow_tags (
    key VARCHAR(250) NOT NULL,
    value VARCHAR(5000),
    run_uuid VARCHAR(32) REFERENCES ddflow_runs(run_uuid),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (key, run_uuid)
);

-- =====================================================
-- 2. PatchTST Model Registry Tables
-- =====================================================

-- Model versions table
CREATE TABLE IF NOT EXISTS dd_model_versions (
    name VARCHAR(256) NOT NULL,
    version INTEGER NOT NULL,
    creation_time BIGINT NOT NULL,
    last_updated_time BIGINT,
    description VARCHAR(5000),
    user_id VARCHAR(256),
    current_stage VARCHAR(20) DEFAULT 'None',
    source VARCHAR(500),
    run_id VARCHAR(32) REFERENCES ddflow_runs(run_uuid),
    status VARCHAR(20) DEFAULT 'READY',
    status_message VARCHAR(500),
    run_link VARCHAR(500),
    storage_location VARCHAR(500),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (name, version)
);

-- Registered models table
CREATE TABLE IF NOT EXISTS dd_registered_models (
    name VARCHAR(256) PRIMARY KEY,
    creation_time BIGINT NOT NULL,
    last_updated_time BIGINT,
    description VARCHAR(5000),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Model version tags
CREATE TABLE IF NOT EXISTS dd_model_version_tags (
    name VARCHAR(256) NOT NULL,
    version INTEGER NOT NULL,
    key VARCHAR(250) NOT NULL,
    value VARCHAR(5000),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (name, version, key),
    FOREIGN KEY (name, version) REFERENCES dd_model_versions(name, version)
);

-- =====================================================
-- 3. Trading Data Tables (TimescaleDB Optimized)
-- =====================================================

-- Market data table (hypertable for time-series optimization)
CREATE TABLE IF NOT EXISTS market_data (
    timestamp TIMESTAMPTZ NOT NULL,
    symbol VARCHAR(32) NOT NULL,
    open_price DECIMAL(20, 8),
    high_price DECIMAL(20, 8),
    low_price DECIMAL(20, 8),
    close_price DECIMAL(20, 8),
    volume BIGINT,
    volume_weighted_average_price DECIMAL(20, 8),
    trade_count INTEGER,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Convert to hypertable for time-series optimization
SELECT create_hypertable('market_data', 'timestamp', if_not_exists => TRUE);

-- PatchTST predictions table
CREATE TABLE IF NOT EXISTS patchtst_predictions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL,
    symbol VARCHAR(32) NOT NULL,
    model_name VARCHAR(256) NOT NULL,
    model_version INTEGER NOT NULL,
    prediction_horizon INTEGER NOT NULL, -- 96 for PatchTST default
    context_length INTEGER NOT NULL,     -- 336 for PatchTST default
    predicted_values JSONB NOT NULL,     -- Array of predicted prices
    confidence_intervals JSONB,          -- Upper/lower bounds
    feature_importance JSONB,            -- Feature importance scores
    input_features JSONB,                -- Input feature values
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_name, model_version) REFERENCES dd_model_versions(name, version)
);

-- Convert predictions to hypertable
SELECT create_hypertable('patchtst_predictions', 'timestamp', if_not_exists => TRUE);

-- =====================================================
-- 4. Airflow Integration Tables
-- =====================================================

-- DD pipeline runs (Airflow DAG tracking)
CREATE TABLE IF NOT EXISTS dd_pipeline_runs (
    run_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    dag_id VARCHAR(250) NOT NULL,
    execution_date TIMESTAMPTZ NOT NULL,
    state VARCHAR(50),
    start_date TIMESTAMPTZ,
    end_date TIMESTAMPTZ,
    ddflow_run_uuid VARCHAR(32) REFERENCES ddflow_runs(run_uuid),
    model_name VARCHAR(256),
    training_metrics JSONB DEFAULT '{}',
    pipeline_config JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- =====================================================
-- 5. System Monitoring Tables
-- =====================================================

-- System health metrics
CREATE TABLE IF NOT EXISTS dd_system_metrics (
    timestamp TIMESTAMPTZ NOT NULL,
    service_name VARCHAR(64) NOT NULL,
    metric_name VARCHAR(128) NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    unit VARCHAR(32),
    tags JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Convert to hypertable
SELECT create_hypertable('dd_system_metrics', 'timestamp', if_not_exists => TRUE);

-- =====================================================
-- 6. Indexes for Performance
-- =====================================================

-- DDflow indexes
CREATE INDEX IF NOT EXISTS idx_ddflow_runs_experiment_id ON ddflow_runs(experiment_id);
CREATE INDEX IF NOT EXISTS idx_ddflow_runs_status ON ddflow_runs(status);
CREATE INDEX IF NOT EXISTS idx_ddflow_runs_start_time ON ddflow_runs(start_time);
CREATE INDEX IF NOT EXISTS idx_ddflow_metrics_run_uuid ON ddflow_metrics(run_uuid);
CREATE INDEX IF NOT EXISTS idx_ddflow_params_run_uuid ON ddflow_params(run_uuid);

-- Model registry indexes
CREATE INDEX IF NOT EXISTS idx_dd_model_versions_name ON dd_model_versions(name);
CREATE INDEX IF NOT EXISTS idx_dd_model_versions_stage ON dd_model_versions(current_stage);
CREATE INDEX IF NOT EXISTS idx_dd_model_versions_run_id ON dd_model_versions(run_id);

-- Market data indexes
CREATE INDEX IF NOT EXISTS idx_market_data_symbol_timestamp ON market_data(symbol, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_market_data_symbol ON market_data(symbol);

-- PatchTST predictions indexes
CREATE INDEX IF NOT EXISTS idx_patchtst_predictions_symbol_timestamp ON patchtst_predictions(symbol, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_patchtst_predictions_model ON patchtst_predictions(model_name, model_version);

-- Pipeline runs indexes
CREATE INDEX IF NOT EXISTS idx_dd_pipeline_runs_dag_id ON dd_pipeline_runs(dag_id);
CREATE INDEX IF NOT EXISTS idx_dd_pipeline_runs_execution_date ON dd_pipeline_runs(execution_date);
CREATE INDEX IF NOT EXISTS idx_dd_pipeline_runs_ddflow_uuid ON dd_pipeline_runs(ddflow_run_uuid);

-- System metrics indexes
CREATE INDEX IF NOT EXISTS idx_dd_system_metrics_service_timestamp ON dd_system_metrics(service_name, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_dd_system_metrics_metric_name ON dd_system_metrics(metric_name);

-- =====================================================
-- 7. Update Functions and Triggers
-- =====================================================

-- Update function for timestamps
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Add triggers for updated_at columns
CREATE TRIGGER update_ddflow_experiments_updated_at BEFORE UPDATE ON ddflow_experiments
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_ddflow_runs_updated_at BEFORE UPDATE ON ddflow_runs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_dd_model_versions_updated_at BEFORE UPDATE ON dd_model_versions
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_dd_registered_models_updated_at BEFORE UPDATE ON dd_registered_models
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_dd_pipeline_runs_updated_at BEFORE UPDATE ON dd_pipeline_runs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- =====================================================
-- 8. Data Retention Policies (TimescaleDB)
-- =====================================================

-- Retention policy for market data (keep 2 years)
SELECT add_retention_policy('market_data', INTERVAL '2 years', if_not_exists => TRUE);

-- Retention policy for predictions (keep 1 year)
SELECT add_retention_policy('patchtst_predictions', INTERVAL '1 year', if_not_exists => TRUE);

-- Retention policy for system metrics (keep 6 months)
SELECT add_retention_policy('dd_system_metrics', INTERVAL '6 months', if_not_exists => TRUE);

-- =====================================================
-- 9. Initial Data Setup
-- =====================================================

-- Default DDflow experiment
INSERT INTO ddflow_experiments (experiment_id, name, artifact_location, creation_time, last_update_time)
VALUES ('0', 'Default', '/app/ddflow_artifacts', EXTRACT(EPOCH FROM NOW()) * 1000, EXTRACT(EPOCH FROM NOW()) * 1000)
ON CONFLICT (experiment_id) DO NOTHING;

-- PatchTST Trading experiment
INSERT INTO ddflow_experiments (experiment_id, name, artifact_location, creation_time, last_update_time)
VALUES ('1', 'PatchTST-Trading-Experiments', '/app/ddflow_artifacts/patchtst', EXTRACT(EPOCH FROM NOW()) * 1000, EXTRACT(EPOCH FROM NOW()) * 1000)
ON CONFLICT (experiment_id) DO NOTHING;

COMMIT;