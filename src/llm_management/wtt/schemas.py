"""
HTTP results, review categories and the three operations in the trained contract.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class SafeSummaryModel(BaseModel):
    """
    Reject extra fields and implicit type conversions at both trust boundaries.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class SafeSummaryRequest(SafeSummaryModel):
    text: str = Field(min_length=1, max_length=20000, repr=False)
    lang: str = "en"


class ReviewReason(StrEnum):
    """
    Stable, content-free categories for the caller's review queue.
    """

    TRANSLATION_UNAVAILABLE = "translation_unavailable"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    INVALID_INPUT = "invalid_input"
    CONFIGURATION = "configuration"
    MASKING = "masking"
    LENGTH = "length"
    OVERLENGTH = "overlength"
    INFERENCE = "inference"
    INVALID_RESPONSE = "invalid_response"
    UNSAFE_OUTPUT = "unsafe_output"


class SafeSummaryError(Exception):
    """
    Carry only a review category across the pipeline, never a provider error body.
    """

    def __init__(self, reason: ReviewReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


class KeepOperation(SafeSummaryModel):
    op: Literal["keep"] = "keep"


class EditOperation(SafeSummaryModel):
    op: Literal["edit"] = "edit"
    text: str = Field(repr=False)


class SummaryOperation(SafeSummaryModel):
    op: Literal["summary"] = "summary"
    text: str = Field(repr=False)


SafeSummaryOperation = Annotated[
    KeepOperation | EditOperation | SummaryOperation, Field(discriminator="op")
]
operation_adapter = TypeAdapter(SafeSummaryOperation)
OperationName = Literal["keep", "edit", "summary"]


class SafeSummarySuccess(SafeSummaryModel):
    """
    Return the validated description and the operation that produced it.
    """

    status: Literal["ok"] = "ok"
    operation: OperationName
    text: str = Field(min_length=1, repr=False)
    translated: bool = False
    masked: bool = False
    reason: None = None


class SafeSummaryReview(SafeSummaryModel):
    """
    Withhold the description and expose only metadata for the review queue.
    """

    status: Literal["review"] = "review"
    operation: None = None
    text: None = None
    translated: bool = False
    masked: bool = False
    reason: ReviewReason = Field(strict=False)


SafeSummaryResult = Annotated[
    SafeSummarySuccess | SafeSummaryReview, Field(discriminator="status")
]
