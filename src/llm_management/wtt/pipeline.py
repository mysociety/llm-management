"""
Clean one description using local masking and a leased private Granite deployment.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Self

import httpx2
from exoscale.api.exceptions import ExoscaleAPIException

from ..deployments.errors import DeploymentServiceError, LLMManagementError
from ..deployments.types import DeploymentInference
from ..inference.errors import ClassifierBusy, ClassifierUnavailable
from ..inference.providers import ResourceProviders
from ..inference.tokenizers import count_prompt_tokens
from ..sanitization import PresidioSanitizer, Sanitized, require_sanitized
from . import model
from .resources import WTTResources
from .sanitization import ANONYMIZATION_MARKER, sanitize
from .schemas import (
    ReviewReason,
    SafeSummaryError,
    SafeSummaryOperation,
    SafeSummaryRequest,
    SafeSummaryResult,
    SafeSummaryReview,
    SafeSummarySuccess,
)
from .validation import check_result, resolve


def review_input(request: SafeSummaryRequest) -> SafeSummaryReview | None:
    """
    Share language routing and basic input checks between the mock and live routes.
    """
    if request.lang == "cy":
        return SafeSummaryReview(reason=ReviewReason.TRANSLATION_UNAVAILABLE)
    if request.lang != "en":
        return SafeSummaryReview(reason=ReviewReason.UNSUPPORTED_LANGUAGE)
    if not request.text.strip() or "<|" in request.text:
        return SafeSummaryReview(reason=ReviewReason.INVALID_INPUT)
    return None


def prepare_input(
    text: str, resources: WTTResources
) -> Sanitized[str] | SafeSummaryReview:
    """
    Run local masking, validation and token counting in one worker before leasing Granite.
    """
    masked = False
    try:
        sanitized = sanitize(text, resources.sanitizer())
        sanitized_text = require_sanitized(sanitized)
        masked = ANONYMIZATION_MARKER in sanitized_text
        check_result(sanitized_text)
    except (ClassifierUnavailable, TypeError, ValueError):
        return SafeSummaryReview(reason=ReviewReason.MASKING, masked=masked)

    try:
        tokens = count_prompt_tokens(resources.tokenizer(), model.messages(sanitized))
    except ClassifierBusy:
        raise
    except (OSError, RuntimeError, ValueError):
        return SafeSummaryReview(reason=ReviewReason.LENGTH, masked=masked)
    if tokens > resources.max_prompt_tokens:
        return SafeSummaryReview(reason=ReviewReason.OVERLENGTH, masked=masked)
    return sanitized


class WTTService:
    """
    Own one lazy HTTP client and the runtime's WTT deployment bindings.
    """

    def __init__(
        self, *, resources: WTTResources | None, deployments: DeploymentInference
    ) -> None:
        self.resources = resources
        self.deployments = deployments
        self.client: httpx2.AsyncClient | None = None

    @classmethod
    def from_config(
        cls,
        *,
        deployments: DeploymentInference,
        providers: ResourceProviders,
        sanitizer: Callable[[], PresidioSanitizer],
    ) -> Self:
        """
        Bind the optional WTT configuration without opening a client or loading models.
        """
        resources = WTTResources.from_config(
            catalog=providers.catalog, providers=providers, sanitizer=sanitizer
        )
        return cls(resources=resources, deployments=deployments)

    async def close(self) -> None:
        """
        Release pooled connections when the owning runtime closes.
        """
        if self.client is not None:
            await self.client.aclose()

    async def _predict(self, sanitized: Sanitized[str]) -> SafeSummaryOperation:
        """
        Lease the deployment once the masked prompt passes the local checks.

        Provider exceptions can contain message text or response bodies.
        ``from None`` suppresses the original exception in formatted tracebacks.
        The caller converts the new error into a review reason.
        """
        assert self.resources is not None
        try:
            async with self.deployments.use(self.resources.deployment) as deployment:
                if self.client is None:
                    self.client = httpx2.AsyncClient(trust_env=False)
                return await model.generate_operation(
                    sanitized, deployment, self.client
                )
        except (
            DeploymentServiceError,
            LLMManagementError,
            ExoscaleAPIException,
            httpx2.HTTPError,
            httpx2.InvalidURL,
            OSError,
            ValueError,
        ):
            raise SafeSummaryError(ReviewReason.INFERENCE) from None

    async def safe_summary(self, request: SafeSummaryRequest) -> SafeSummaryResult:
        """
        Prepare the description locally, request one operation and validate its result.
        """
        if review := review_input(request):
            return review
        if self.resources is None:
            return SafeSummaryReview(reason=ReviewReason.CONFIGURATION)

        sanitized = await asyncio.to_thread(prepare_input, request.text, self.resources)
        if isinstance(sanitized, SafeSummaryReview):
            return sanitized

        sanitized_text = require_sanitized(sanitized)
        masked = ANONYMIZATION_MARKER in sanitized_text
        try:
            operation = await self._predict(sanitized)
            result = await asyncio.to_thread(resolve, sanitized_text, operation)
        except SafeSummaryError as exc:
            return SafeSummaryReview(reason=exc.reason, masked=masked)
        return SafeSummarySuccess(
            operation=operation.op,
            text=result,
            masked=masked or ANONYMIZATION_MARKER in result,
        )
