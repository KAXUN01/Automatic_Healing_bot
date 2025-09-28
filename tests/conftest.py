"""
Pytest configuration and fixtures for the Autonomous Healing Bot test suite
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from src.utils.config import Config


@pytest.fixture
def sample_config():
    """Provide a sample configuration for testing."""
    return {
        "system": {
            "name": "Test Healing Bot",
            "version": "1.0.0",
            "environment": "testing"
        },
        "models": {
            "anomaly_detection": {
                "lstm": {
                    "sequence_length": 10,
                    "hidden_units": 32,
                    "epochs": 5
                }
            }
        },
        "data": {
            "raw_data_path": "data/raw",
            "processed_data_path": "data/processed"
        }
    }


@pytest.fixture
def temp_config_file(sample_config):
    """Create a temporary configuration file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        import yaml
        yaml.dump(sample_config, f)
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    Path(temp_path).unlink(missing_ok=True)


@pytest.fixture
def config(temp_config_file):
    """Provide a Config instance for testing."""
    return Config(temp_config_file)


@pytest.fixture
def sample_data():
    """Provide sample data for testing."""
    np.random.seed(42)
    
    # Generate sample time series data
    n_samples = 1000
    n_features = 10
    
    # Normal data
    normal_data = np.random.normal(0, 1, (n_samples, n_features))
    
    # Anomalous data
    anomaly_indices = np.random.choice(n_samples, size=50, replace=False)
    anomalous_data = normal_data.copy()
    anomalous_data[anomaly_indices] += np.random.normal(0, 3, (50, n_features))
    
    return {
        "features": anomalous_data,
        "labels": np.zeros(n_samples),
        "anomaly_indices": anomaly_indices
    }


@pytest.fixture
def sample_logs():
    """Provide sample log data for testing."""
    logs = [
        {"timestamp": "2024-01-01T10:00:00Z", "level": "INFO", "message": "Container started"},
        {"timestamp": "2024-01-01T10:01:00Z", "level": "ERROR", "message": "Connection timeout"},
        {"timestamp": "2024-01-01T10:02:00Z", "level": "WARNING", "message": "High CPU usage"},
        {"timestamp": "2024-01-01T10:03:00Z", "level": "INFO", "message": "Container restarted"},
    ]
    return logs


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_environment():
    """Mock environment for reinforcement learning testing."""
    class MockEnvironment:
        def __init__(self):
            self.state = np.zeros(10)
            self.done = False
            
        def reset(self):
            self.state = np.zeros(10)
            self.done = False
            return self.state
            
        def step(self, action):
            # Simple mock environment
            self.state += np.random.normal(0, 0.1, 10)
            reward = np.random.normal(0, 1)
            self.done = np.random.random() < 0.1
            return self.state, reward, self.done, {}
    
    return MockEnvironment()


# Test markers
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "e2e: marks tests as end-to-end tests")
    config.addinivalue_line("markers", "gpu: marks tests that require GPU")
