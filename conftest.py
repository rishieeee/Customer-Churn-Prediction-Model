"""Pytest configuration file.

This file helps pytest discover the src package by adding
the project root to Python's module search path.
"""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
