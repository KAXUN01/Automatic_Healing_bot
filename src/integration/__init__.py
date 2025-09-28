"""
Integration Module for the Autonomous Healing Bot

This module provides the main integration components that combine all system
modules into a unified healing bot system.

Components:
- Main healing bot orchestrator
- API server for external communication
- Web dashboard for monitoring
- Human oversight mechanisms
"""

from .healing_bot import HealingBot
from .api_server import APIServer
from .dashboard import Dashboard
from .human_oversight import HumanOversight

__all__ = [
    "HealingBot",
    "APIServer",
    "Dashboard", 
    "HumanOversight"
]
