-- =====================================================
-- DD Trading System - Airflow Database Initialization
-- Version: 1.0
-- Description: Airflow metadata database setup for DD pipelines
-- =====================================================

-- Create airflow database if not exists (run as superuser)
-- This script assumes it's running in the ddflow database context

-- =====================================================
-- 1. Airflow User and Permission Setup
-- =====================================================

-- Create airflow user if not exists (PostgreSQL specific)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_user WHERE usename = 'airflow') THEN
        CREATE USER airflow WITH PASSWORD 'airflow2024';
    END IF;
END
$$;

-- Grant necessary permissions
GRANT CONNECT ON DATABASE ddflow TO airflow;
GRANT USAGE ON SCHEMA public TO airflow;
GRANT CREATE ON SCHEMA public TO airflow;

-- =====================================================
-- 2. Airflow Variable Configuration
-- =====================================================

-- Create variables table for Airflow (if not created by airflow db init)
CREATE TABLE IF NOT EXISTS airflow_variable (
    id SERIAL PRIMARY KEY,
    key VARCHAR(250) UNIQUE NOT NULL,
    val TEXT,
    description TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Insert DD Trading specific variables
INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_ddflow_uri', 'http://ddflow:5000', 'DDflow tracking server URI for DD Trading')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_model_registry_uri', 'http://ddflow:5000', 'Model registry URI for PatchTST models')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_experiment_name', 'PatchTST-Trading-Experiments', 'Default experiment name for DD Trading')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_data_path', '/opt/airflow/data', 'Data directory path for DD Trading')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_model_path', '/opt/airflow/models', 'Model storage path for DD Trading')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('patchtst_context_length', '336', 'PatchTST model context length (input sequence)')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('patchtst_prediction_length', '96', 'PatchTST model prediction length (forecast horizon)')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('patchtst_patch_length', '16', 'PatchTST patch length for tokenization')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_batch_size', '8', 'Training batch size for DD models')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_learning_rate', '0.0001', 'Learning rate for DD model training')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('dd_trading_training_epochs', '100', 'Number of training epochs for DD models')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

INSERT INTO airflow_variable (key, val, description) VALUES
    ('redis_url', 'redis://redis:6379/0', 'Redis URL for caching and task queuing')
ON CONFLICT (key) DO UPDATE SET val = EXCLUDED.val, updated_at = CURRENT_TIMESTAMP;

-- =====================================================
-- 3. Airflow Connection Configuration
-- =====================================================

-- Create connections table for Airflow (if not created by airflow db init)
CREATE TABLE IF NOT EXISTS airflow_connection (
    id SERIAL PRIMARY KEY,
    conn_id VARCHAR(250) UNIQUE NOT NULL,
    conn_type VARCHAR(500) NOT NULL,
    description TEXT,
    host VARCHAR(500),
    schema VARCHAR(500),
    login VARCHAR(500),
    password VARCHAR(5000),
    port INTEGER,
    extra TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- DDflow connection
INSERT INTO airflow_connection (conn_id, conn_type, description, host, port, extra) VALUES
    ('ddflow_default', 'http', 'DDflow tracking server connection', 'ddflow', 5000, '{"endpoint": "/api/2.0/mlflow"}')
ON CONFLICT (conn_id) DO UPDATE SET 
    conn_type = EXCLUDED.conn_type,
    description = EXCLUDED.description,
    host = EXCLUDED.host,
    port = EXCLUDED.port,
    extra = EXCLUDED.extra,
    updated_at = CURRENT_TIMESTAMP;

-- PostgreSQL connection for DD Trading
INSERT INTO airflow_connection (conn_id, conn_type, description, host, port, login, password, schema) VALUES
    ('postgres_dd_trading', 'postgres', 'DD Trading PostgreSQL database', 'postgres', 5432, 'ddops', 'ddops2024', 'ddflow')
ON CONFLICT (conn_id) DO UPDATE SET 
    conn_type = EXCLUDED.conn_type,
    description = EXCLUDED.description,
    host = EXCLUDED.host,
    port = EXCLUDED.port,
    login = EXCLUDED.login,
    password = EXCLUDED.password,
    schema = EXCLUDED.schema,
    updated_at = CURRENT_TIMESTAMP;

-- Redis connection
INSERT INTO airflow_connection (conn_id, conn_type, description, host, port, schema) VALUES
    ('redis_default', 'redis', 'Redis cache and message broker', 'redis', 6379, '0')
ON CONFLICT (conn_id) DO UPDATE SET 
    conn_type = EXCLUDED.conn_type,
    description = EXCLUDED.description,
    host = EXCLUDED.host,
    port = EXCLUDED.port,
    schema = EXCLUDED.schema,
    updated_at = CURRENT_TIMESTAMP;

-- =====================================================
-- 4. DD Trading Specific Tables
-- =====================================================

-- DAG run tracking with DD integration
CREATE TABLE IF NOT EXISTS dd_dag_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    dag_id VARCHAR(250) NOT NULL,
    execution_date TIMESTAMPTZ NOT NULL,
    run_id VARCHAR(250) NOT NULL,
    state VARCHAR(50),
    start_date TIMESTAMPTZ,
    end_date TIMESTAMPTZ,
    ddflow_run_uuid VARCHAR(32),
    model_performance JSONB DEFAULT '{}',
    pipeline_metrics JSONB DEFAULT '{}',
    artifacts_path TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (dag_id, execution_date)
);

-- Task instance tracking for DD pipelines
CREATE TABLE IF NOT EXISTS dd_task_instances (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    dag_run_id UUID REFERENCES dd_dag_runs(id) ON DELETE CASCADE,
    task_id VARCHAR(250) NOT NULL,
    run_id VARCHAR(250) NOT NULL,
    state VARCHAR(50),
    start_date TIMESTAMPTZ,
    end_date TIMESTAMPTZ,
    duration INTERVAL,
    task_metrics JSONB DEFAULT '{}',
    logs TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Model training job queue
CREATE TABLE IF NOT EXISTS dd_training_queue (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name VARCHAR(256) NOT NULL,
    priority INTEGER DEFAULT 5,
    status VARCHAR(50) DEFAULT 'QUEUED', -- QUEUED, RUNNING, COMPLETED, FAILED
    config JSONB NOT NULL DEFAULT '{}',
    scheduled_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    dag_run_id UUID REFERENCES dd_dag_runs(id),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- =====================================================
-- 5. Indexes for Performance
-- =====================================================

CREATE INDEX IF NOT EXISTS idx_dd_dag_runs_dag_id ON dd_dag_runs(dag_id);
CREATE INDEX IF NOT EXISTS idx_dd_dag_runs_execution_date ON dd_dag_runs(execution_date);
CREATE INDEX IF NOT EXISTS idx_dd_dag_runs_state ON dd_dag_runs(state);
CREATE INDEX IF NOT EXISTS idx_dd_dag_runs_ddflow_uuid ON dd_dag_runs(ddflow_run_uuid);

CREATE INDEX IF NOT EXISTS idx_dd_task_instances_dag_run_id ON dd_task_instances(dag_run_id);
CREATE INDEX IF NOT EXISTS idx_dd_task_instances_task_id ON dd_task_instances(task_id);
CREATE INDEX IF NOT EXISTS idx_dd_task_instances_state ON dd_task_instances(state);

CREATE INDEX IF NOT EXISTS idx_dd_training_queue_status ON dd_training_queue(status);
CREATE INDEX IF NOT EXISTS idx_dd_training_queue_priority ON dd_training_queue(priority);
CREATE INDEX IF NOT EXISTS idx_dd_training_queue_scheduled_at ON dd_training_queue(scheduled_at);

-- =====================================================
-- 6. Functions and Triggers
-- =====================================================

-- Update triggers for timestamp management
CREATE TRIGGER update_airflow_variable_updated_at BEFORE UPDATE ON airflow_variable
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_airflow_connection_updated_at BEFORE UPDATE ON airflow_connection
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_dd_dag_runs_updated_at BEFORE UPDATE ON dd_dag_runs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_dd_task_instances_updated_at BEFORE UPDATE ON dd_task_instances
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_dd_training_queue_updated_at BEFORE UPDATE ON dd_training_queue
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- =====================================================
-- 7. Default Admin User Creation
-- =====================================================

-- Create admin user table for initial setup
CREATE TABLE IF NOT EXISTS dd_admin_users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(250) UNIQUE NOT NULL,
    email VARCHAR(500),
    firstname VARCHAR(250),
    lastname VARCHAR(250),
    role VARCHAR(100) DEFAULT 'Admin',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Insert default admin user
INSERT INTO dd_admin_users (username, email, firstname, lastname, role) VALUES
    ('ddadmin', 'ddadmin@trade.com', 'DD', 'Admin', 'Admin')
ON CONFLICT (username) DO NOTHING;

-- =====================================================
-- 8. Monitoring and Alerting Setup
-- =====================================================

-- Pipeline alert rules
CREATE TABLE IF NOT EXISTS dd_alert_rules (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    rule_name VARCHAR(256) NOT NULL,
    dag_id VARCHAR(250),
    task_id VARCHAR(250),
    condition_type VARCHAR(100) NOT NULL, -- DURATION_EXCEEDED, FAILURE_RATE, MEMORY_USAGE
    threshold_value DOUBLE PRECISION,
    alert_channel VARCHAR(100), -- EMAIL, SLACK, WEBHOOK
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Insert default alert rules
INSERT INTO dd_alert_rules (rule_name, dag_id, condition_type, threshold_value, alert_channel) VALUES
    ('PatchTST Training Duration Alert', 'patchtst_training_pipeline', 'DURATION_EXCEEDED', 3600, 'EMAIL'),
    ('DD Pipeline Failure Alert', NULL, 'FAILURE_RATE', 0.8, 'EMAIL'),
    ('Model Serving Memory Alert', 'model_deployment_pipeline', 'MEMORY_USAGE', 0.9, 'EMAIL')
ON CONFLICT DO NOTHING;

COMMIT;