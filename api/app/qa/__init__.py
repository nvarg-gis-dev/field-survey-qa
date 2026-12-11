"""QA engine: validates surveyed points against a reference layer.

Pure Python with no I/O. Callers build :class:`ReferenceAsset` and
:class:`SurveyPoint` objects, call :func:`run_qa`, and get a
:class:`QAReport` back. See :mod:`app.qa.engine` for the pipeline and
:mod:`app.qa.checks` for the individual rules.
"""

from .engine import run_qa
from .models import (
    CheckCode,
    Issue,
    PointResult,
    PointStatus,
    QAReport,
    QASettings,
    QASummary,
    ReferenceAsset,
    Severity,
    SurveyPoint,
)

__all__ = [
    "CheckCode",
    "Issue",
    "PointResult",
    "PointStatus",
    "QAReport",
    "QASettings",
    "QASummary",
    "ReferenceAsset",
    "Severity",
    "SurveyPoint",
    "run_qa",
]
