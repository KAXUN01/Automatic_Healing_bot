"""
Autonomous AI Bot for Self-Healing and Proactive Server Health Management

This package contains the core components for an autonomous AI bot that combines:
- Anomaly detection using machine learning
- Reinforcement learning for self-healing
- Explainable AI for transparent decision-making

Author: Group 29 - BICT Honors Degree 2025
Supervisor: Mrs. Sankani Heenkenda
University: University of Sri Jayewardenepura, Faculty of Technology
"""

__version__ = "1.0.0"
__author__ = "Group 29 - BICT Honors Degree 2025"
__email__ = "ict21926@fot.sjp.ac.lk"

# Core modules
from .anomaly_detection import AnomalyDetector
from .reinforcement_learning import HealingAgent
from .explainability import ExplainabilityEngine
from .integration import HealingBot
from .monitoring import SystemMonitor

__all__ = [
    "AnomalyDetector",
    "HealingAgent", 
    "ExplainabilityEngine",
    "HealingBot",
    "SystemMonitor"
]
