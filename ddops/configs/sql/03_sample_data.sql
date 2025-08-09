-- =====================================================
-- DD Trading System - Sample Data Initialization
-- Version: 1.0
-- Description: Sample data for testing and development
-- =====================================================

-- =====================================================
-- 1. Sample Market Data for PatchTST Training
-- =====================================================

-- Insert sample market data (AAPL, TSLA, MSFT)
-- This represents 30 days of hourly data for testing
INSERT INTO market_data (timestamp, symbol, open_price, high_price, low_price, close_price, volume, volume_weighted_average_price, trade_count) VALUES
-- AAPL sample data (last 30 days hourly)
('2025-01-01 09:30:00+00', 'AAPL', 150.25, 152.30, 149.80, 151.75, 1250000, 151.23, 8500),
('2025-01-01 10:30:00+00', 'AAPL', 151.75, 153.20, 151.40, 152.90, 980000, 152.45, 7200),
('2025-01-01 11:30:00+00', 'AAPL', 152.90, 154.15, 152.60, 153.80, 1100000, 153.35, 7800),
('2025-01-01 12:30:00+00', 'AAPL', 153.80, 154.90, 153.20, 154.25, 890000, 154.12, 6900),
('2025-01-01 13:30:00+00', 'AAPL', 154.25, 155.40, 153.95, 155.10, 1350000, 154.85, 9200),
('2025-01-01 14:30:00+00', 'AAPL', 155.10, 156.25, 154.80, 155.95, 1150000, 155.52, 8100),
('2025-01-01 15:30:00+00', 'AAPL', 155.95, 157.10, 155.60, 156.80, 1600000, 156.38, 10500),

-- TSLA sample data
('2025-01-01 09:30:00+00', 'TSLA', 245.50, 248.75, 244.20, 247.85, 2100000, 246.95, 12000),
('2025-01-01 10:30:00+00', 'TSLA', 247.85, 250.10, 246.90, 249.45, 1850000, 248.76, 11200),
('2025-01-01 11:30:00+00', 'TSLA', 249.45, 251.80, 248.70, 250.95, 1950000, 250.23, 11800),
('2025-01-01 12:30:00+00', 'TSLA', 250.95, 252.40, 249.85, 251.75, 1650000, 251.24, 10500),
('2025-01-01 13:30:00+00', 'TSLA', 251.75, 253.90, 251.20, 253.25, 2200000, 252.78, 13500),
('2025-01-01 14:30:00+00', 'TSLA', 253.25, 255.10, 252.80, 254.60, 2050000, 254.19, 12800),
('2025-01-01 15:30:00+00', 'TSLA', 254.60, 256.45, 254.15, 255.90, 2300000, 255.53, 14200),

-- MSFT sample data
('2025-01-01 09:30:00+00', 'MSFT', 380.75, 383.20, 379.50, 382.15, 850000, 381.65, 5800),
('2025-01-01 10:30:00+00', 'MSFT', 382.15, 384.90, 381.80, 383.75, 750000, 383.21, 5200),
('2025-01-01 11:30:00+00', 'MSFT', 383.75, 385.40, 383.10, 384.85, 820000, 384.38, 5600),
('2025-01-01 12:30:00+00', 'MSFT', 384.85, 386.60, 384.20, 385.95, 690000, 385.43, 4900),
('2025-01-01 13:30:00+00', 'MSFT', 385.95, 388.10, 385.40, 387.25, 920000, 386.84, 6200),
('2025-01-01 14:30:00+00', 'MSFT', 387.25, 389.50, 386.80, 388.90, 880000, 388.36, 6000),
('2025-01-01 15:30:00+00', 'MSFT', 388.90, 390.75, 388.30, 390.15, 1100000, 389.78, 7400);

-- =====================================================
-- 2. Sample PatchTST Model Registration
-- =====================================================

-- Register sample PatchTST model
INSERT INTO dd_registered_models (name, creation_time, last_updated_time, description) VALUES
('PatchTST-Trading-Model', EXTRACT(EPOCH FROM NOW()) * 1000, EXTRACT(EPOCH FROM NOW()) * 1000, 'PatchTST model for stock price prediction and trading signals')
ON CONFLICT (name) DO UPDATE SET 
    last_updated_time = EXCLUDED.last_updated_time,
    description = EXCLUDED.description;

-- Create sample DDflow run
INSERT INTO ddflow_runs (
    run_uuid, 
    name, 
    source_type, 
    source_name, 
    user_id, 
    status, 
    start_time, 
    end_time, 
    experiment_id,
    artifact_uri
) VALUES (
    'sample-patchtst-run-001',
    'PatchTST Sample Training Run',
    'LOCAL',
    'scripts/create_sample_model.py',
    'dd_system',
    'FINISHED',
    EXTRACT(EPOCH FROM NOW()) * 1000,
    EXTRACT(EPOCH FROM (NOW() + INTERVAL '30 minutes')) * 1000,
    '1',
    '/app/ddflow_artifacts/patchtst/sample-patchtst-run-001'
) ON CONFLICT (run_uuid) DO NOTHING;

-- Add sample model version
INSERT INTO dd_model_versions (
    name, 
    version, 
    creation_time, 
    last_updated_time,
    description,
    user_id,
    current_stage,
    source,
    run_id,
    status,
    storage_location
) VALUES (
    'PatchTST-Trading-Model',
    1,
    EXTRACT(EPOCH FROM NOW()) * 1000,
    EXTRACT(EPOCH FROM NOW()) * 1000,
    'Initial PatchTST model trained on AAPL, TSLA, MSFT data',
    'dd_system',
    'Staging',
    '/app/trade_tech/patchtst_model.py',
    'sample-patchtst-run-001',
    'READY',
    '/app/ddflow_artifacts/patchtst/models/PatchTST-Trading-Model/1'
) ON CONFLICT (name, version) DO UPDATE SET
    last_updated_time = EXCLUDED.last_updated_time,
    current_stage = EXCLUDED.current_stage,
    status = EXCLUDED.status;

-- Add model parameters
INSERT INTO ddflow_params (key, value, run_uuid) VALUES
('context_length', '336', 'sample-patchtst-run-001'),
('prediction_length', '96', 'sample-patchtst-run-001'),
('patch_length', '16', 'sample-patchtst-run-001'),
('stride', '8', 'sample-patchtst-run-001'),
('d_model', '128', 'sample-patchtst-run-001'),
('n_heads', '8', 'sample-patchtst-run-001'),
('n_layers', '3', 'sample-patchtst-run-001'),
('learning_rate', '0.0001', 'sample-patchtst-run-001'),
('batch_size', '8', 'sample-patchtst-run-001'),
('epochs', '100', 'sample-patchtst-run-001'),
('optimizer', 'AdamW', 'sample-patchtst-run-001')
ON CONFLICT (key, run_uuid) DO UPDATE SET value = EXCLUDED.value;

-- Add model metrics
INSERT INTO ddflow_metrics (key, value, timestamp, run_uuid, step) VALUES
('train_loss', 0.0234, EXTRACT(EPOCH FROM (NOW() + INTERVAL '10 minutes')) * 1000, 'sample-patchtst-run-001', 50),
('val_loss', 0.0267, EXTRACT(EPOCH FROM (NOW() + INTERVAL '10 minutes')) * 1000, 'sample-patchtst-run-001', 50),
('train_mse', 0.0234, EXTRACT(EPOCH FROM (NOW() + INTERVAL '15 minutes')) * 1000, 'sample-patchtst-run-001', 75),
('val_mse', 0.0267, EXTRACT(EPOCH FROM (NOW() + INTERVAL '15 minutes')) * 1000, 'sample-patchtst-run-001', 75),
('train_mae', 0.1234, EXTRACT(EPOCH FROM (NOW() + INTERVAL '20 minutes')) * 1000, 'sample-patchtst-run-001', 100),
('val_mae', 0.1456, EXTRACT(EPOCH FROM (NOW() + INTERVAL '20 minutes')) * 1000, 'sample-patchtst-run-001', 100),
('r2_score', 0.856, EXTRACT(EPOCH FROM (NOW() + INTERVAL '30 minutes')) * 1000, 'sample-patchtst-run-001', 100),
('mape', 2.34, EXTRACT(EPOCH FROM (NOW() + INTERVAL '30 minutes')) * 1000, 'sample-patchtst-run-001', 100)
ON CONFLICT (key, timestamp, run_uuid, step) DO UPDATE SET value = EXCLUDED.value;

-- Add model tags
INSERT INTO ddflow_tags (key, value, run_uuid) VALUES
('model_type', 'PatchTST', 'sample-patchtst-run-001'),
('framework', 'PyTorch', 'sample-patchtst-run-001'),
('task', 'time_series_forecasting', 'sample-patchtst-run-001'),
('domain', 'finance', 'sample-patchtst-run-001'),
('status', 'production_ready', 'sample-patchtst-run-001'),
('author', 'DD Trading System', 'sample-patchtst-run-001'),
('version', '1.0.0', 'sample-patchtst-run-001')
ON CONFLICT (key, run_uuid) DO UPDATE SET value = EXCLUDED.value;

-- Add model version tags
INSERT INTO dd_model_version_tags (name, version, key, value) VALUES
('PatchTST-Trading-Model', 1, 'deployment_ready', 'true'),
('PatchTST-Trading-Model', 1, 'performance_validated', 'true'),
('PatchTST-Trading-Model', 1, 'target_symbols', 'AAPL,TSLA,MSFT'),
('PatchTST-Trading-Model', 1, 'training_data_period', '2024-12-01_2025-01-01'),
('PatchTST-Trading-Model', 1, 'model_size_mb', '12.5')
ON CONFLICT (name, version, key) DO UPDATE SET value = EXCLUDED.value;

-- =====================================================
-- 3. Sample PatchTST Predictions
-- =====================================================

-- Insert sample predictions for the next 96 hours (4 days)
INSERT INTO patchtst_predictions (
    timestamp,
    symbol,
    model_name,
    model_version,
    prediction_horizon,
    context_length,
    predicted_values,
    confidence_intervals,
    feature_importance,
    input_features,
    metadata
) VALUES (
    CURRENT_TIMESTAMP,
    'AAPL',
    'PatchTST-Trading-Model',
    1,
    96,
    336,
    '[157.2, 157.8, 158.1, 157.9, 158.5, 159.2, 159.8, 160.1, 159.7, 160.3]', -- First 10 predictions
    '{"lower": [156.1, 156.6, 156.9, 156.7, 157.3, 158.0, 158.6, 158.9, 158.5, 159.1], "upper": [158.3, 159.0, 159.3, 159.1, 159.7, 160.4, 161.0, 161.3, 160.9, 161.5]}',
    '{"close_price": 0.45, "volume": 0.23, "high_price": 0.15, "low_price": 0.12, "open_price": 0.05}',
    '{"last_close": 156.8, "avg_volume": 1200000, "volatility": 0.025, "rsi": 68.5, "macd": 0.45}',
    '{"prediction_time": "2025-08-09T00:00:00Z", "model_confidence": 0.87, "market_regime": "bullish"}'
),
(
    CURRENT_TIMESTAMP,
    'TSLA',
    'PatchTST-Trading-Model',
    1,
    96,
    336,
    '[256.5, 257.2, 258.1, 257.8, 259.2, 260.1, 261.3, 262.0, 261.5, 262.8]', -- First 10 predictions
    '{"lower": [254.2, 254.8, 255.6, 255.3, 256.6, 257.4, 258.5, 259.1, 258.6, 259.8], "upper": [258.8, 259.6, 260.6, 260.3, 261.8, 262.8, 264.1, 264.9, 264.4, 265.8]}',
    '{"close_price": 0.52, "volume": 0.28, "high_price": 0.12, "low_price": 0.08}',
    '{"last_close": 255.9, "avg_volume": 2000000, "volatility": 0.035, "rsi": 72.1, "macd": 0.82}',
    '{"prediction_time": "2025-08-09T00:00:00Z", "model_confidence": 0.82, "market_regime": "bullish"}'
),
(
    CURRENT_TIMESTAMP,
    'MSFT',
    'PatchTST-Trading-Model',
    1,
    96,
    336,
    '[391.2, 391.8, 392.5, 392.1, 393.4, 394.2, 394.9, 395.6, 395.1, 396.0]', -- First 10 predictions
    '{"lower": [389.5, 390.1, 390.7, 390.3, 391.5, 392.2, 392.8, 393.4, 392.9, 393.7], "upper": [392.9, 393.5, 394.3, 393.9, 395.3, 396.2, 397.0, 397.8, 397.3, 398.3]}',
    '{"close_price": 0.48, "volume": 0.21, "high_price": 0.18, "low_price": 0.13}',
    '{"last_close": 390.15, "avg_volume": 900000, "volatility": 0.018, "rsi": 65.3, "macd": 0.35}',
    '{"prediction_time": "2025-08-09T00:00:00Z", "model_confidence": 0.91, "market_regime": "neutral"}'
);

-- =====================================================
-- 4. Sample Training Queue Jobs
-- =====================================================

-- Add some training jobs to the queue
INSERT INTO dd_training_queue (model_name, priority, status, config, scheduled_at) VALUES
('PatchTST-Trading-Model-v2', 1, 'QUEUED', 
 '{"symbols": ["AAPL", "TSLA", "MSFT", "GOOGL"], "context_length": 336, "prediction_length": 96, "epochs": 150, "batch_size": 16}', 
 CURRENT_TIMESTAMP + INTERVAL '1 hour'),
 
('PatchTST-Crypto-Model', 3, 'QUEUED',
 '{"symbols": ["BTC-USD", "ETH-USD"], "context_length": 168, "prediction_length": 48, "epochs": 200, "batch_size": 8}',
 CURRENT_TIMESTAMP + INTERVAL '3 hours'),
 
('PatchTST-Sector-ETF', 2, 'QUEUED',
 '{"symbols": ["XLF", "XLK", "XLE", "XLI"], "context_length": 504, "prediction_length": 120, "epochs": 100, "batch_size": 12}',
 CURRENT_TIMESTAMP + INTERVAL '6 hours');

-- =====================================================
-- 5. Sample System Metrics
-- =====================================================

-- Insert sample system metrics for monitoring
INSERT INTO dd_system_metrics (timestamp, service_name, metric_name, metric_value, unit, tags) VALUES
(NOW() - INTERVAL '1 minute', 'ddflow', 'cpu_usage_percent', 25.4, 'percent', '{"container": "trade_dd_ddflow", "type": "system"}'),
(NOW() - INTERVAL '1 minute', 'ddflow', 'memory_usage_mb', 512.8, 'megabytes', '{"container": "trade_dd_ddflow", "type": "system"}'),
(NOW() - INTERVAL '1 minute', 'ddflow', 'disk_usage_percent', 45.2, 'percent', '{"container": "trade_dd_ddflow", "type": "system"}'),

(NOW() - INTERVAL '1 minute', 'model-serving', 'requests_per_second', 12.5, 'rps', '{"container": "trade_dd_model_serving", "type": "api"}'),
(NOW() - INTERVAL '1 minute', 'model-serving', 'response_time_ms', 89.3, 'milliseconds', '{"container": "trade_dd_model_serving", "type": "api"}'),
(NOW() - INTERVAL '1 minute', 'model-serving', 'prediction_accuracy', 0.87, 'ratio', '{"container": "trade_dd_model_serving", "type": "ml"}'),

(NOW() - INTERVAL '1 minute', 'postgres', 'active_connections', 15, 'count', '{"container": "trade_dd_postgres", "type": "database"}'),
(NOW() - INTERVAL '1 minute', 'postgres', 'query_time_avg_ms', 23.7, 'milliseconds', '{"container": "trade_dd_postgres", "type": "database"}'),

(NOW() - INTERVAL '1 minute', 'redis', 'memory_usage_mb', 128.5, 'megabytes', '{"container": "trade_dd_redis", "type": "cache"}'),
(NOW() - INTERVAL '1 minute', 'redis', 'operations_per_second', 245.8, 'ops', '{"container": "trade_dd_redis", "type": "cache"}');

-- =====================================================
-- 6. Sample Alert Configuration
-- =====================================================

-- Update existing alert rules with more realistic thresholds
UPDATE dd_alert_rules SET 
    threshold_value = 1800,  -- 30 minutes for training duration
    is_active = true
WHERE rule_name = 'PatchTST Training Duration Alert';

UPDATE dd_alert_rules SET 
    threshold_value = 0.9,   -- 90% memory usage
    is_active = true
WHERE rule_name = 'Model Serving Memory Alert';

-- Add sample pipeline run
INSERT INTO dd_dag_runs (dag_id, execution_date, run_id, state, start_date, end_date, ddflow_run_uuid, model_performance, pipeline_metrics) VALUES
('patchtst_training_pipeline', 
 CURRENT_TIMESTAMP - INTERVAL '2 hours',
 'manual__' || TO_CHAR(CURRENT_TIMESTAMP, 'YYYY-MM-DD"T"HH24:MI:SS'),
 'success',
 CURRENT_TIMESTAMP - INTERVAL '2 hours',
 CURRENT_TIMESTAMP - INTERVAL '1 hour 30 minutes',
 'sample-patchtst-run-001',
 '{"r2_score": 0.856, "mape": 2.34, "mae": 0.1234}',
 '{"data_quality_score": 0.95, "training_time_minutes": 28.5, "model_size_mb": 12.5}'
) ON CONFLICT (dag_id, execution_date) DO NOTHING;

COMMIT;

-- =====================================================
-- 7. Data Validation Queries (for verification)
-- =====================================================

-- Uncomment these to verify the data was inserted correctly:
-- SELECT COUNT(*) as market_data_count FROM market_data;
-- SELECT COUNT(*) as predictions_count FROM patchtst_predictions;
-- SELECT name, version, current_stage FROM dd_model_versions;
-- SELECT key, value FROM ddflow_params WHERE run_uuid = 'sample-patchtst-run-001' LIMIT 5;
-- SELECT key, value FROM ddflow_metrics WHERE run_uuid = 'sample-patchtst-run-001' LIMIT 5;