"""Bundled fictional sample corpus for wheel installs and clean quick starts."""
from pathlib import Path

def sample_corpus() -> Path:
    return Path(__file__).resolve().parent / "sample_data"
