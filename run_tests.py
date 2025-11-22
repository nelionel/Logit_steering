"""
Test runner script for the GPT-OSS conversation system.

Run all tests or specific test modules.
"""
import sys
import os
import pytest

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_all_tests():
    """Run all tests with verbose output."""
    print("Running all tests...\n")
    exit_code = pytest.main([
        "tests/",
        "-v",
        "--tb=short",
        "-s"
    ])
    return exit_code


def run_logit_tests():
    """Run only logit amplification tests."""
    print("Running logit amplification tests...\n")
    exit_code = pytest.main([
        "tests/test_logit_amplifier.py",
        "-v",
        "-s"
    ])
    return exit_code


def run_chat_tests():
    """Run only chat template tests."""
    print("Running chat template tests...\n")
    exit_code = pytest.main([
        "tests/test_chat_templates.py",
        "-v",
        "-s"
    ])
    return exit_code


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run tests for GPT-OSS conversation system")
    parser.add_argument(
        "--module",
        choices=["all", "logit", "chat"],
        default="all",
        help="Which test module to run"
    )
    
    args = parser.parse_args()
    
    if args.module == "all":
        exit_code = run_all_tests()
    elif args.module == "logit":
        exit_code = run_logit_tests()
    elif args.module == "chat":
        exit_code = run_chat_tests()
    
    sys.exit(exit_code)


