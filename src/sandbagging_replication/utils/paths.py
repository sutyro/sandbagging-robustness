"""Project paths, computed from this file's location (independent of the working directory)."""

from pathlib import Path

# src/sandbagging_replication/utils/paths.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"
