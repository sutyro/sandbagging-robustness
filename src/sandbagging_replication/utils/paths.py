"""Project paths, computed from this file's location (independent of the working directory)."""

from pathlib import Path

# src/sandbagging_replication/utils/paths.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"  # local question cache, not committed
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"  # raw Inspect logs: contain the questions, not committed
SAMPLES_CSV = RESULTS_DIR / "samples.csv"  # one row per sample, no question or reply text
