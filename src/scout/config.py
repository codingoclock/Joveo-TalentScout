"""Configuration constants, confidence thresholds, and environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Core pipeline thresholds
MIN_RELEVANT: int = 30
TARGET_POSTINGS: int = 100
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

# Dimension-specific consistency rules (to be tuned with real runs)
CONSISTENCY_RULES: dict[str, dict[str, float]] = {
    "demand": {
        "min_relevant_share": 0.40,       # >= 40% of fetched postings are relevant
        "max_single_employer_share": 0.60, # no single employer > 60% of relevant postings
    },
    "compensation": {
        "min_disclosed_count": 10,        # >= 10 postings with non-predicted salary
        "max_iqr_to_median_ratio": 0.75,  # (p75 - p25) / median <= 0.75
    },
    "skills": {
        "min_postings_with_skills": 0.50, # >= 50% of relevant postings yield >= 1 skill
        "min_top_skill_share": 0.20,      # top skill appears in >= 20% of relevant postings
    },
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
