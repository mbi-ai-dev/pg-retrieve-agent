"""Characters that can be neither stored nor sent (docs/spec.md 7.1)."""

from __future__ import annotations

import re
from typing import Any

_BAD = re.compile("[\x00\ud800-\udfff]")


def clean(value: Any) -> Any:
    """JSON data without NUL and lone surrogates. PostgreSQL refuses both, UTF-8 the second.

    Each is replaced by one character, so positions in the text stay valid.
    """
    if isinstance(value, str):
        return _BAD.sub("\ufffd", value)
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    return value
