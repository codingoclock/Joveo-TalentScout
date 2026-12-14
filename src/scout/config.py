"""Configuration constants, confidence thresholds, and environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Core pipeline thresholds
MIN_RELEVANT: int = 30
TARGET_POSTINGS: int = 250
MAX_POSTINGS: int = 300
BATCH_SIZE: int = 50
MAX_BROADEN: int = 2
MAX_CLARIFY_ROUNDS: int = 2

# Confidence thresholds:
# High   = n >= 30 AND consistent evidence
# Medium = 10 <= n <= 29, OR n >= 30 with mixed evidence
# Low    = n < 10
HIGH_CONFIDENCE_MIN_N: int = 30
MEDIUM_CONFIDENCE_MIN_N: int = 10

# Dimension-specific consistency rules (configurable)
CONSISTENCY_RULES: dict[str, dict[str, float]] = {
    "demand": {
        "min_relevant_share": 0.50,       # relevant_share >= 0.5
    },
    "compensation": {
        "max_iqr_to_median_ratio": 0.35,  # IQR / median <= 0.35 for High confidence
        "max_iqr_to_median_for_band": 1.0,  # IQR / median > 1.0 hides salary band & median
        "min_disclosed_for_band": 5,      # < 5 disclosed -> band is null
    },
    "skills": {
        "min_top_skill_share": 0.40,      # skill in >= 40% of postings
    },
}

# Hiring outlook thresholds (configurable)
OUTLOOK_THRESHOLDS: dict[str, float] = {
    "hard_min_estimated_market": 750,
    "hard_min_14d_share": 0.50,
    "competitive_min_estimated_market": 150,
    "competitive_min_employers": 20,
}

# Per-currency annual salary plausibility bounds (after hourly x2080 / monthly x12 normalization)
SALARY_BOUNDS_ANNUAL: dict[str, tuple[float, float]] = {
    "USD": (20_000.0, 600_000.0),
    "INR": (150_000.0, 25_000_000.0),
    "GBP": (15_000.0, 400_000.0),
    "EUR": (15_000.0, 400_000.0),
    "CAD": (25_000.0, 500_000.0),
    "AUD": (30_000.0, 550_000.0),
    "SGD": (24_000.0, 500_000.0),
    "NZD": (25_000.0, 500_000.0),
    "CHF": (30_000.0, 600_000.0),
    "BRL": (18_000.0, 1_500_000.0),
    "MXN": (60_000.0, 3_000_000.0),
    "PLN": (36_000.0, 1_000_000.0),
    "ZAR": (60_000.0, 4_000_000.0),
}
DEFAULT_SALARY_BOUNDS_ANNUAL: tuple[float, float] = (10_000.0, 1_000_000.0)

# Configured FX rates to USD (rate, as-of date) used only when conversion is required
FX_RATES_TO_USD: dict[str, tuple[float, str]] = {
    "USD": (1.0, "2026-12-01"),
    "INR": (0.0118, "2026-12-01"),
    "GBP": (1.27, "2026-12-01"),
    "EUR": (1.06, "2026-12-01"),
    "CAD": (0.71, "2026-12-01"),
    "AUD": (0.65, "2026-12-01"),
    "SGD": (0.74, "2026-12-01"),
}

DEFAULT_PRIMARY_MODEL: str = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL: str = "gemini-3.8-flash"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    adzuna_app_id: str
    adzuna_app_key: str
    google_api_key: str
    gemini_model: str
    gemini_fallback_model: str


def get_settings() -> Settings:
    """Load and return runtime settings from environment variables."""
    load_dotenv()
    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_PRIMARY_MODEL).strip() or DEFAULT_PRIMARY_MODEL,
        gemini_fallback_model=(
            os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip() or DEFAULT_FALLBACK_MODEL
        ),
    )
