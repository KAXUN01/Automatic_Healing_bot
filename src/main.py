#!/usr/bin/env python3
"""
Main entry point for the Autonomous Healing Bot

This module provides the main application interface for the healing bot system.
It orchestrates all components including anomaly detection, reinforcement learning,
and explainability features.

Author: Group 29 - BICT Honors Degree 2025
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.config import Config
from utils.logger import setup_logger
from integration.healing_bot import HealingBot
from monitoring.system_monitor import SystemMonitor


def main():
    """Main entry point for the healing bot application."""
    parser = argparse.ArgumentParser(
        description="Autonomous AI Bot for Self-Healing and Proactive Server Health Management"
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "serve", "evaluate"],
        default="serve",
        help="Operation mode: train models, serve API, or evaluate system"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the API server"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config(args.config)
    
    # Setup logging
    logger = setup_logger(
        level=args.log_level,
        log_file=config.get("logging.file", "results/logs/healing_bot.log")
    )
    
    logger.info("Starting Autonomous Healing Bot")
    logger.info(f"Configuration loaded from: {args.config}")
    logger.info(f"Operation mode: {args.mode}")
    
    try:
        if args.mode == "train":
            # Training mode - train all models
            from training.train_models import train_all_models
            train_all_models(config)
            
        elif args.mode == "serve":
            # Serve mode - start API server
            from api.server import start_server
            start_server(config, port=args.port)
            
        elif args.mode == "evaluate":
            # Evaluation mode - run system evaluation
            from evaluation.evaluate_system import evaluate_system
            evaluate_system(config)
            
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
