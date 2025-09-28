"""
Explainable AI Module for the Autonomous Healing Bot

This module provides explainability features to make AI decisions transparent
and understandable for human administrators.

Methods implemented:
- LIME (Local Interpretable Model-agnostic Explanations)
- SHAP (SHapley Additive exPlanations)
- Attention mechanisms
- Feature importance analysis
- Natural language explanations
"""

from .lime_explainer import LIMEExplainer
from .shap_explainer import SHAPExplainer
from .attention_explainer import AttentionExplainer
from .explainability_engine import ExplainabilityEngine
from .nlp_explainer import NLPExplainer

__all__ = [
    "LIMEExplainer",
    "SHAPExplainer",
    "AttentionExplainer",
    "ExplainabilityEngine",
    "NLPExplainer"
]
