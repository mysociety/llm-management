"""
Resolve model operations against the exact normalized input.
"""

from __future__ import annotations

import re

from .sanitization import (
    ANONYMIZATION_MARKER,
    IDENTIFIER,
    check_subject,
    normalize_markers,
)
from .schemas import (
    EditOperation,
    ReviewReason,
    SafeSummaryError,
    SafeSummaryOperation,
    SummaryOperation,
)

EDIT_TOKENS = re.compile(
    ANONYMIZATION_MARKER + "|" + IDENTIFIER.pattern + r"|\w+|[^\w]"
)


def marker_end_positions(source: list[str], starts: set[int]) -> set[int]:
    """
    Find every position reachable by consuming one output marker.

    A marker can copy an existing marker or replace a span of whole tokens.
    A new span cannot cross an existing marker or start or end with whitespace.
    """
    ends: set[int] = set()
    inside_span = False
    for index, token in enumerate(source):
        if token == ANONYMIZATION_MARKER:
            inside_span = False
            if index in starts:
                ends.add(index + 1)
        elif not token.isspace():
            inside_span = inside_span or index in starts
            if inside_span:
                ends.add(index + 1)
    return ends


def replacement_only(original: str, result: str) -> bool:
    """
    Require each change to replace a nonempty span with a new marker.

    For "Ask Alice Smith today", the marker in "Ask <ANONYMIZED> today"
    could initially end after Alice or Smith. Matching the rest of the text
    rules out the first position without backtracking.
    """
    if result.count(ANONYMIZATION_MARKER) <= original.count(ANONYMIZATION_MARKER):
        return False
    source = EDIT_TOKENS.findall(original)
    positions = {0}
    for token in EDIT_TOKENS.findall(result):
        if token == ANONYMIZATION_MARKER:
            positions = marker_end_positions(source, positions)
        else:
            positions = {
                index + 1
                for index in positions
                if index < len(source) and source[index] == token
            }
        if not positions:
            return False
    return len(source) in positions


def check_result(text: str) -> None:
    """
    Apply the same placeholder, identifier and subject checks before and after inference.
    """
    visible = text.replace(ANONYMIZATION_MARKER, " ")
    if "<|" in visible or re.search(r"<[A-Z_]+(?:_\d+)?>", visible, re.I):
        raise ValueError("Unexpected placeholder")
    if IDENTIFIER.search(visible):
        raise ValueError("Possible residual identifier")
    check_subject(visible)


def resolve(original: str, operation: SafeSummaryOperation) -> str:
    """
    Keep the prepared text, allow only additional masks, or validate a shorter summary.
    """
    text = normalize_markers(original)
    result = text
    if isinstance(operation, EditOperation):
        result = operation.text
        if not replacement_only(text, result):
            raise SafeSummaryError(ReviewReason.UNSAFE_OUTPUT)
    elif isinstance(operation, SummaryOperation):
        result = operation.text
        if len(result.split()) >= len(text.split()):
            raise SafeSummaryError(ReviewReason.UNSAFE_OUTPUT)
        if set(re.findall(r"\d+", result)) - set(re.findall(r"\d+", text)):
            raise SafeSummaryError(ReviewReason.UNSAFE_OUTPUT)
    try:
        check_result(result)
    except ValueError:
        raise SafeSummaryError(ReviewReason.UNSAFE_OUTPUT) from None
    return result
