#!/usr/bin/env python3
"""
Setup script for Autonomous AI Bot for Self-Healing and Proactive Server Health Management
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="autonomous-healing-bot",
    version="1.0.0",
    author="Group 29 - BICT Honors Degree 2025",
    author_email="ict21926@fot.sjp.ac.lk",
    description="Autonomous AI Bot for Self-Healing and Proactive Server Health Management in Distributed Systems",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/group29/autonomous-healing-bot",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Monitoring",
        "Topic :: System :: Distributed Computing",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "pre-commit>=3.3.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
            "myst-parser>=2.0.0",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "ipykernel>=6.25.0",
            "notebook>=6.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "healing-bot=src.main:main",
            "healing-bot-train=src.training.train_models:main",
            "healing-bot-eval=src.evaluation.evaluate_system:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
