-- Create custom types for status fields to ensure data consistency.
CREATE TYPE run_status AS ENUM ('started', 'running', 'completed', 'failed');
CREATE TYPE environment_type AS ENUM ('development', 'staging', 'production');

-- Table to track datasets and their versions (e.g., from DVC).
CREATE TABLE datasets (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    version VARCHAR(255) NOT NULL,
    path TEXT, -- Path to data or a DVC/.dvc file
    metadata JSONB, -- Extra info like number of samples, subjects, etc.
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(name, version)
);

COMMENT ON TABLE datasets IS 'Tracks versions of datasets used for training and evaluation.';

-- Table to log each training run/experiment.
CREATE TABLE training_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_name VARCHAR(255),
    status run_status DEFAULT 'started',
    start_time TIMESTAMPTZ DEFAULT NOW(),
    end_time TIMESTAMPTZ,
    hyperparameters JSONB,
    dataset_id INTEGER REFERENCES datasets(id),
    source_code_ref VARCHAR(255), -- e.g., Git commit hash
    created_at TIMESTAMPTZ DEFAULT NOW()
);

COMMENT ON TABLE training_runs IS 'Logs machine learning experiment runs and their configurations.';

-- Table to act as a model registry for trained artifacts.
CREATE TABLE model_artifacts (
    id SERIAL PRIMARY KEY,
    training_run_id UUID REFERENCES training_runs(id) ON DELETE CASCADE,
    model_name VARCHAR(255) NOT NULL, -- e.g., 'iris_cnn', 'fusion_model'
    version VARCHAR(50) NOT NULL, -- e.g., 'v1.2.0' or a semantic version
    artifact_path TEXT NOT NULL, -- Path to the model file (e.g., in S3 or local filesystem)
    metadata JSONB, -- e.g., class labels, input/output schema
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(model_name, version)
);

COMMENT ON TABLE model_artifacts IS 'Registry for versioned, trained model artifacts.';

-- Table to store evaluation results against different datasets.
CREATE TABLE evaluation_results (
    id SERIAL PRIMARY KEY,
    model_artifact_id INTEGER REFERENCES model_artifacts(id) ON DELETE CASCADE,
    dataset_id INTEGER REFERENCES datasets(id), -- The dataset used for evaluation
    metrics JSONB NOT NULL, -- Stores all evaluation metrics, e.g., {"accuracy": 0.98, "eer": 0.02}
    evaluated_at TIMESTAMPTZ DEFAULT NOW()
);

COMMENT ON TABLE evaluation_results IS 'Stores evaluation metrics for a model artifact on a specific dataset.';

-- Table to track model deployments to different environments.
CREATE TABLE deployments (
    id SERIAL PRIMARY KEY,
    model_artifact_id INTEGER REFERENCES model_artifacts(id),
    environment environment_type NOT NULL,
    deployment_time TIMESTAMPTZ DEFAULT NOW(),
    is_active BOOLEAN DEFAULT TRUE,
    UNIQUE(environment, is_active) WHERE (is_active = TRUE) -- Ensures only one active model per environment
);

COMMENT ON TABLE deployments IS 'Tracks the deployment history of models to various environments.';

-- Table to log inference requests for monitoring.
CREATE TABLE inference_logs (
    id BIGSERIAL PRIMARY KEY,
    deployment_id INTEGER REFERENCES deployments(id),
    request_timestamp TIMESTAMPTZ DEFAULT NOW(),
    response_timestamp TIMESTAMPTZ,
    request_payload_ref TEXT, -- Reference to input data to avoid storing large blobs
    response_payload JSONB, -- The model's prediction output
    ground_truth VARCHAR(255) -- Optional: For collecting feedback and monitoring accuracy
);

COMMENT ON TABLE inference_logs IS 'Logs incoming requests and predictions for monitoring and analysis.';

-- Add indexes for frequently queried columns
CREATE INDEX idx_training_runs_status ON training_runs(status);
CREATE INDEX idx_model_artifacts_name ON model_artifacts(model_name);
CREATE INDEX idx_deployments_env_active ON deployments(environment, is_active);
CREATE INDEX idx_inference_logs_req_time ON inference_logs(request_timestamp);
