"""
Count and send the exact masked-v2 chat request to the leased Granite deployment.
"""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx2
from pydantic import BaseModel, Field, ValidationError

from ..deployments.types import RunningDeployment
from ..sanitization import Sanitized, require_sanitized
from .schemas import (
    ReviewReason,
    SafeSummaryError,
    SafeSummaryOperation,
    operation_adapter,
)

OUTPUT_TOKENS = 512
CONTRACT = files("llm_management.wtt").joinpath("contract")
PROMPT = CONTRACT.joinpath("SYSTEM-PROMPT.txt").read_text(encoding="utf-8")
OUTPUT_SCHEMA = CONTRACT.joinpath("OUTPUT-SCHEMA.json").read_text(encoding="utf-8")


def output_schema() -> dict[str, Any]:
    """
    Return a fresh copy of the trained root anyOf grammar for each request.
    """
    return json.loads(OUTPUT_SCHEMA)


class CompletionMessage(BaseModel):
    """
    Only the completion fields used to reject refusals and tool calls are needed.
    """

    content: str = Field(repr=False)
    refusal: str | None = None
    tool_calls: list[Any] | None = None


class CompletionChoice(BaseModel):
    finish_reason: Literal["stop"]
    message: CompletionMessage


class Completion(BaseModel):
    choices: list[CompletionChoice] = Field(min_length=1, max_length=1)


def parse_completion(content: bytes) -> SafeSummaryOperation:
    """
    Accept exactly one finished operation without repairing or logging bad output.
    """
    try:
        message = Completion.model_validate_json(content).choices[0].message
        if message.refusal or message.tool_calls:
            raise SafeSummaryError(ReviewReason.INVALID_RESPONSE)
        return operation_adapter.validate_json(message.content)
    except ValidationError:
        raise SafeSummaryError(ReviewReason.INVALID_RESPONSE) from None


def messages(sanitized: Sanitized[str]) -> list[dict[str, str]]:
    """
    Use identical attested content for token counting and transport.
    """
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": require_sanitized(sanitized)},
    ]


def completion_url(base_url: str) -> str:
    """
    Only allow plaintext HTTP for a loopback deployment.
    """
    url = urlsplit(base_url)
    loopback = url.scheme == "http" and url.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    if not url.hostname or url.username is not None or url.query or url.fragment:
        raise SafeSummaryError(ReviewReason.INFERENCE)
    if url.scheme != "https" and not loopback:
        raise SafeSummaryError(ReviewReason.INFERENCE)
    return base_url.rstrip("/") + "/chat/completions"


async def generate_operation(
    sanitized: Sanitized[str], deployment: RunningDeployment, client: httpx2.AsyncClient
) -> SafeSummaryOperation:
    """
    Send one attested request with strict decoding and no redirects or retries.
    """
    state = deployment.state
    if not state.api_key:
        raise SafeSummaryError(ReviewReason.INFERENCE)
    response = await client.post(
        completion_url(state.deployment_url),
        headers={"Authorization": "Bearer " + state.api_key},
        follow_redirects=False,
        timeout=120,
        json={
            "model": deployment.config.model,
            "messages": messages(sanitized),
            "temperature": 0,
            "max_tokens": OUTPUT_TOKENS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "WttSafeSummary",
                    "strict": True,
                    "schema": output_schema(),
                },
            },
        },
    )
    response.raise_for_status()
    return parse_completion(response.content)
