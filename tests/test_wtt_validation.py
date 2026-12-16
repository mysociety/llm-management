"""
Exercise WTT contracts, local masking and edit validation without HTTP or inference.
"""

from __future__ import annotations

import hashlib

import pytest
from pydantic import TypeAdapter, ValidationError

from llm_management.sanitization import PresidioSanitizer, require_sanitized
from llm_management.wtt import model
from llm_management.wtt.sanitization import sanitize
from llm_management.wtt.schemas import (
    EditOperation,
    KeepOperation,
    ReviewReason,
    SafeSummaryError,
    SafeSummaryResult,
    SafeSummaryReview,
    SafeSummarySuccess,
    SummaryOperation,
)
from llm_management.wtt.validation import replacement_only, resolve

result_adapter = TypeAdapter(SafeSummaryResult)


def test_keep_preserves_original_wording() -> None:
    """
    Keep preserves the writer's tone and punctuation, including strong language.
    """
    original = "Keep the damn school open!"
    assert resolve(original, KeepOperation()) == original


@pytest.mark.parametrize(
    ("summary", "valid"),
    [
        pytest.param("Save buses.", True, id="fewer-words"),
        pytest.param("Save our buses.", False, id="same-word-count-fewer-characters"),
        pytest.param("Please save local buses.", False, id="more-words"),
    ],
)
def test_summary_must_reduce_word_count(summary: str, valid: bool) -> None:
    """
    A summary must use fewer words even if the proposed wording is plausible.
    """
    original = "Save local buses."
    operation = SummaryOperation(text=summary)
    if valid:
        assert resolve(original, operation) == summary
    else:
        with pytest.raises(SafeSummaryError, match="unsafe_output"):
            resolve(original, operation)


@pytest.mark.parametrize(
    ("edited", "valid"),
    [
        pytest.param("<ANONYMIZED> <ANONYMIZED> Save buses.", True, id="mask-name"),
        pytest.param(
            "<ANONYMIZED> <ANONYMIZED> Save buses!", False, id="changed-punctuation"
        ),
        pytest.param("<ANONYMIZED> Save buses.", False, id="merged-masks"),
        pytest.param(
            "A<ANONYMIZED> <ANONYMIZED> Save buses.", False, id="partial-name"
        ),
    ],
)
def test_edit_only_allows_additional_anonymisation(edited: str, valid: bool) -> None:
    """
    An edit may mask the whole name while preserving the existing marker and
    every character outside the redaction.
    """
    original = "Alice <ANONYMIZED> Save buses."
    operation = EditOperation(text=edited)
    if valid:
        assert resolve(original, operation) == edited
    else:
        with pytest.raises(SafeSummaryError, match="unsafe_output"):
            resolve(original, operation)


@pytest.mark.parametrize(
    ("source", "masked"),
    [
        ("Near Ash Grove and Ash Grove", "Near <ANONYMIZED> and <ANONYMIZED>"),
        ("Buses on 21a-23 main road SW1A 1AA", "Buses on <ANONYMIZED>"),
        (
            "Contact Alice Smith about REF-1234",
            "Contact <ANONYMIZED> about <ANONYMIZED>",
        ),
        (
            "Buses for <PERSON_12> and <PHONE_NUMBER_3>",
            "Buses for <ANONYMIZED> and <ANONYMIZED>",
        ),
        ("Keep the damn school open!", "Keep the damn school open!"),
    ],
)
def test_local_masking(sanitizer: PresidioSanitizer, source: str, masked: str) -> None:
    assert require_sanitized(sanitize(source, sanitizer)) == masked


@pytest.mark.parametrize(
    ("original", "edited", "valid"),
    [
        ("Ask Alice Smith today", "Ask <ANONYMIZED> today", True),
        ("A B A B A", "<ANONYMIZED> B <ANONYMIZED>", True),
        ("A <ANONYMIZED> B", "<ANONYMIZED> <ANONYMIZED> <ANONYMIZED>", True),
        ("A <ANONYMIZED> B C", "<ANONYMIZED> <ANONYMIZED>", False),
        ("A B", "A<ANONYMIZED>", False),
        ("Ask Alice now", "Ask <ANONYMIZED>now", False),
    ],
)
def test_marker_boundaries(original: str, edited: str, valid: bool) -> None:
    assert replacement_only(original, edited) is valid


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "review", "text": "Private", "reason": ReviewReason.MASKING},
        {"status": "review", "operation": "keep", "reason": ReviewReason.MASKING},
        {"status": "review"},
        {"status": "ok", "text": "Streetlighting"},
        {"status": "ok", "operation": "keep"},
        {
            "status": "ok",
            "operation": "keep",
            "text": "Streetlighting",
            "reason": ReviewReason.MASKING,
        },
    ],
)
def test_reject_contradictory_results(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        result_adapter.validate_python(fields)


def test_masked_v2_training_contract() -> None:
    """
    Match the prompt and root anyOf grammar exported from the original implementation.
    """
    assert (
        hashlib.sha256(model.PROMPT.encode()).hexdigest()
        == "9761a56dec4d2a4a7e8d1b018b663ae7a964ab0de62f468d81efbef654ae9777"
    )
    assert (
        hashlib.sha256(model.OUTPUT_SCHEMA.encode()).hexdigest()
        == "ebe20418b67fc5b914f18597068b4e5f2c9a5af3036b783e379fd8bea6d4255f"
    )


@pytest.mark.parametrize(
    "result",
    [
        SafeSummarySuccess(operation="keep", text="Streetlighting"),
        SafeSummaryReview(reason=ReviewReason.MASKING),
    ],
)
def test_result_round_trip(result: SafeSummaryResult) -> None:
    assert result_adapter.validate_python(result.model_dump(mode="json")) == result
