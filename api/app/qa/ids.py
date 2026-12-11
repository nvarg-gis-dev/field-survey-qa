r"""Asset ID normalization.

Field crews and back-office systems type the same ID differently
(``"p-12"``, ``" P-12 "``, ``"P-12\\t"``). Comparing raw strings would report
false ``NOT_IN_REFERENCE`` and miss real ``DUPLICATE_ID`` cases, so every ID
goes through one canonical form before matching. The rules are deliberately
conservative: we only remove differences that can never be meaningful
(surrounding/repeated whitespace and letter case). We do *not* strip leading
zeros or punctuation, because ``"P-012"`` and ``"P-12"`` may genuinely be two
different assets in some inventories.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from .models import DEFAULT_PLACEHOLDER_IDS

_WHITESPACE = re.compile(r"\s+")


def canonical_id(raw: object) -> str:
    """Return the canonical text of an ID: trimmed, single-spaced, upper case.

    Non-string values (for example integers from a CSV column) are converted
    with ``str`` first; ``None`` becomes an empty string. Floats with no
    fractional part are rendered without ``.0`` because spreadsheets often turn
    ``1234`` into ``1234.0``.
    """
    if raw is None:
        return ""
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    return _WHITESPACE.sub(" ", str(raw)).strip().upper()


def is_placeholder_id(raw: object, placeholders: Collection[str] = DEFAULT_PLACEHOLDER_IDS) -> bool:
    """Return ``True`` when ``raw`` means "no ID" (blank, NULL, N/A, ``-`` ...).

    ``placeholders`` must already be upper case (``QASettings`` guarantees it).
    """
    return canonical_id(raw) in placeholders


def normalize_id(
    raw: object, placeholders: Collection[str] = DEFAULT_PLACEHOLDER_IDS
) -> str | None:
    """Return the matching key for ``raw``, or ``None`` if it is a placeholder."""
    key = canonical_id(raw)
    return None if key in placeholders else key
