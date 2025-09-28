#!/usr/bin/env python3
"""
Project setup script for Autonomous Healing Bot

This script initializes the project environment, installs dependencies,
and sets up the development environment.

Author: Group 29 - BICT Honors Degree 2025
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def setup_environment():
    """Set up the development environment."""
    print("🚀 Setting up Autonomous Healing Bot project...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing Python dependencies"):
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Install development dependencies
    if not run_command("pip install -e .[dev]", "Installing development dependencies"):
        print("⚠️  Development dependencies installation failed, continuing...")
    
    # Create necessary directories
    directories = [
        "data/raw", "data/processed", "data/external",
        "results/models", "results/logs", "results/reports",
        "notebooks/data_exploration", "notebooks/model_development", "notebooks/experiments"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    # Set up pre-commit hooks
    if run_command("pre-commit install", "Setting up pre-commit hooks"):
        print("✅ Pre-commit hooks installed")
    else:
        print("⚠️  Pre-commit hooks setup failed, continuing...")
    
    print("\n🎉 Project setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Activate your virtual environment")
    print("2. Run tests: pytest tests/")
    print("3. Start development: python src/main.py --help")
    print("4. Open Jupyter notebooks: jupyter notebook")


def main():
    """Main setup function."""
    try:
        setup_environment()
    except KeyboardInterrupt:
        print("\n⚠️  Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Setup failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
