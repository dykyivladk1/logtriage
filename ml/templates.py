"""Template extraction for leakage analysis.

A template is the log message with variable parts (numbers, hex words,
quoted values, node ids) replaced by placeholders. It is used only to
detect near-duplicate templates across splits and to report metrics on
unseen templates; it is not a model feature.
"""

import re

# Match the variable parts that appear in BGL messages.
_VARS = [
    re.compile(r"\b0[xX][0-9a-fA-F]+\b"),  # hex with 0x prefix first
    re.compile(r"\b\d+(?:\.\d+)?\b"),  # integers and decimals
    re.compile(r"\b[0-9a-fA-F]{6,}\b"),  # long hex words / addresses
    re.compile(r"\d+"),  # catch-all for digits glued to letters (e.g. "5s")
    re.compile(r"<[^>]*>"),  # angle-bracketed values
    re.compile(r'"[^"]*"'),  # quoted strings
    re.compile(r"\b\w+=\S+"),  # key=value pairs
]

_PLACEHOLDER = "<*>"


def template_of(text: str) -> str:
    """Collapse variable parts of a log message into a stable template string.

    Applied repeatedly until the result stops changing so overlapping
    patterns (e.g. a decimal inside key=value) fully normalize.
    """
    result = text.strip()
    for _ in range(3):
        previous = result
        for pattern in _VARS:
            result = pattern.sub(_PLACEHOLDER, result)
        if result == previous:
            break
    return result
