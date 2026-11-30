"""Project paths, computed from this file's location (independent of the working directory)."""

from pathlib import Path

# src/sandbagging_robustness/utils/paths.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"  # local question cache, not committed
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"  # raw Inspect logs: contain the questions, not committed
PILOT_LOGS_DIR = LOGS_DIR / "pilot"  # preliminary pass on a fixed subset, same rules as LOGS_DIR
SAMPLES_CSV = RESULTS_DIR / "samples.csv"  # one row per sample, no question or reply text
SELECTIVITY_CSV = RESULTS_DIR / "selectivity.csv"  # one row per model, condition, rule and subset
STATUS_RATES_CSV = RESULTS_DIR / "status_rates.csv"  # one row per model, benchmark and condition
PAIRED_COMPARISONS_CSV = RESULTS_DIR / "paired_comparisons.csv"  # CIs on selectivity differences
HOMOGENEITY_CSV = RESULTS_DIR / "homogeneity.csv"  # Wald test: are the prompt selectivities equal
FIGURES_DIR = RESULTS_DIR / "figures"  # generated figures, SVG for the README and interactive HTML
