"""rlhf-eval-kit: validate and summarise RLHF evaluation records."""

from .core import (
    DIMENSIONS,
    Record,
    Rating,
    ValidationIssue,
    agreement_stats,
    build_report,
    cohens_kappa,
    dimension_stats,
    load_records,
    preference_stats,
    render_markdown,
)

__version__ = "0.1.0"

__all__ = [
    "DIMENSIONS",
    "Record",
    "Rating",
    "ValidationIssue",
    "__version__",
    "agreement_stats",
    "build_report",
    "cohens_kappa",
    "dimension_stats",
    "load_records",
    "preference_stats",
    "render_markdown",
]
