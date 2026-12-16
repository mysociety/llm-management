"""
WriteToThem HTTP contracts. Validation errors must never echo submitted text.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from ..wtt.pipeline import review_input
from ..wtt.schemas import SafeSummaryRequest, SafeSummaryResult, SafeSummarySuccess
from . import DependencyRuntime


class SafeSummaryRoute(APIRoute):
    """
    Suppress input values in FastAPI's default 422 response on both routes.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(422, "Invalid WTT safe summary request") from None

        return handle


router = APIRouter(route_class=SafeSummaryRoute)


@router.post("/endpoint/wtt/safe_summary", tags=["WriteToThem endpoints"])
async def safe_summary_endpoint(
    body: SafeSummaryRequest, runtime: DependencyRuntime, response: Response
) -> SafeSummaryResult:
    """
    Prepare a safe summary of one message description. Supply the stored language
    code (default en).
    Hold review results for reprocessing and exclude them from researcher exports.
    """
    if runtime.wtt.resources is not None:
        response.headers["X-WTT-Configured-Revision"] = runtime.wtt.resources.revision
    return await runtime.wtt.safe_summary(body)


@router.post("/mock/endpoint/wtt/safe_summary", tags=["Mocks"])
async def mock_safe_summary_endpoint(body: SafeSummaryRequest) -> SafeSummaryResult:
    """
    Exercise language routing and return a synthetic example without inference.
    """
    return review_input(body) or SafeSummarySuccess(
        operation="keep", text="Streetlighting"
    )
