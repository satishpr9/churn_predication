"""Central configuration, file paths, temporal windows, and business ROI parameters."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class TemporalSplitConfig:
    """Out-of-time (OOT) split dates to prevent target leakage."""

    # Customers are observed up to snapshot_date, and churn is measured in the next 30 days.
    train_snapshot_date: str = "2026-08-31"
    test_snapshot_date: str = "2026-10-31"
    prediction_horizon_days: int = 30


@dataclass(frozen=True)
class BusinessROIConfig:
    """Unit economics used to convert probabilities into profit-optimal decisions."""

    retention_offer_cost: float = 25.0      # Cost of CSM outreach + incentive per targeted user
    avg_saved_ltv: float = 420.0            # Expected retained gross margin if churn is prevented
    save_rate_if_targeted: float = 0.35     # Fraction of true churners saved by intervention


RANDOM_SEED = 42
