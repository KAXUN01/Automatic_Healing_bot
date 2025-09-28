"""
Base anomaly detector class for the Autonomous Healing Bot

This module provides the base class and interface for all anomaly detection models.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from pathlib import Path

from ..utils.logger import LoggerMixin


class AnomalyDetector(ABC, LoggerMixin):
    """
    Abstract base class for anomaly detection models.
    
    All anomaly detection models should inherit from this class and implement
    the required abstract methods.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the anomaly detector.
        
        Args:
            config: Configuration dictionary for the detector
        """
        self.config = config
        self.model = None
        self.is_trained = False
        self.feature_names = []
        self.threshold = 0.5
        
    @abstractmethod
    def train(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Train the anomaly detection model.
        
        Args:
            X: Training features
            y: Training labels (optional for unsupervised methods)
            
        Returns:
            Dictionary containing training metrics
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies in the given data.
        
        Args:
            X: Features to predict on
            
        Returns:
            Array of anomaly scores (0-1, higher = more anomalous)
        """
        pass
    
    @abstractmethod
    def predict_binary(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """
        Predict binary anomaly labels.
        
        Args:
            X: Features to predict on
            threshold: Threshold for binary classification
            
        Returns:
            Array of binary labels (0 = normal, 1 = anomaly)
        """
        pass
    
    def save_model(self, path: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            path: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # This should be implemented by subclasses
        self._save_model_impl(str(model_path))
        self.logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            path: Path to load the model from
        """
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # This should be implemented by subclasses
        self._load_model_impl(str(model_path))
        self.is_trained = True
        self.logger.info(f"Model loaded from {path}")
    
    @abstractmethod
    def _save_model_impl(self, path: str) -> None:
        """Implementation-specific model saving."""
        pass
    
    @abstractmethod
    def _load_model_impl(self, path: str) -> None:
        """Implementation-specific model loading."""
        pass
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores if available.
        
        Returns:
            Array of feature importance scores or None if not available
        """
        return None
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            "model_type": self.__class__.__name__,
            "is_trained": self.is_trained,
            "feature_count": len(self.feature_names),
            "threshold": self.threshold,
            "config": self.config
        }
