"""Central configuration: paths, constants and modelling choices.

Paths can be overridden with environment variables (useful for tests / deployment):
    AQI_DATA_PATH, AQI_MODELS_DIR, AQI_REPORTS_DIR
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(os.environ.get("AQI_DATA_PATH", ROOT / "data" / "city_day.csv"))
MODELS_DIR = Path(os.environ.get("AQI_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.environ.get("AQI_REPORTS_DIR", ROOT / "reports"))

# Xylene is dropped: ~61% of its values are missing (decision made in Milestone 2).
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]
DROPPED_COLUMNS = ["Xylene", "AQI_Bucket"]   # AQI_Bucket is derived from AQI -> would leak the target

# Pollutants that have official CPCB breakpoints (used for the domain-knowledge features)
CPCB_POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]

HORIZONS = [1, 2, 3]            # forecast 1, 2 and 3 days ahead (direct multi-horizon strategy)
TRAIN_END = "2018-12-31"        # chronological split: train <= this date, test after it
FFILL_LIMIT = 3                 # forward-fill pollutant gaps of at most 3 days (past values only)
RANDOM_STATE = 42
