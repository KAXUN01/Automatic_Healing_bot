#!/usr/bin/env python3
"""
Test runner script for Autonomous Healing Bot

This script runs the complete test suite with proper configuration.

Author: Group 29 - BICT Honors Degree 2025
"""

import subprocess
import sys
import argparse
from pathlib import Path


def run_tests(test_type="all", verbose=False, coverage=False):
    """
    Run tests with specified configuration.
    
    Args:
        test_type: Type of tests to run (unit, integration, e2e, all)
        verbose: Enable verbose output
        coverage: Generate coverage report
    """
    print(f"🧪 Running {test_type} tests...")
    
    # Base pytest command
    cmd = ["pytest"]
    
    # Add test directory based on type
    if test_type == "unit":
        cmd.append("tests/unit/")
    elif test_type == "integration":
        cmd.append("tests/integration/")
    elif test_type == "e2e":
        cmd.append("tests/e2e/")
    else:  # all
        cmd.append("tests/")
    
    # Add verbose flag
    if verbose:
        cmd.append("-v")
    
    # Add coverage
    if coverage:
        cmd.extend(["--cov=src", "--cov-report=html", "--cov-report=term"])
    
    # Add other useful flags
    cmd.extend([
        "--tb=short",
        "--strict-markers",
        "--disable-warnings"
    ])
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✅ All tests passed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Tests failed with exit code {e.returncode}")
        return False


def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description="Run tests for Autonomous Healing Bot")
    parser.add_argument(
        "--type",
        choices=["unit", "integration", "e2e", "all"],
        default="all",
        help="Type of tests to run"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--coverage", "-c",
        action="store_true",
        help="Generate coverage report"
    )
    
    args = parser.parse_args()
    
    success = run_tests(
        test_type=args.type,
        verbose=args.verbose,
        coverage=args.coverage
    )
    
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
