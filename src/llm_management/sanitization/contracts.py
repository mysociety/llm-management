"""
Immutable snapshots of locally sanitized input.

Sanitization can miss identifiers. Never accept an attestation from an API client.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, cast

from pydantic import TypeAdapter

T = TypeVar("T")
_SEAL = object()


@dataclass(frozen=True, init=False)
class Sanitized(Generic[T]):
    """
    Store a sanitized value as an immutable JSON snapshot.

    Construction requires the internal seal. Each access decodes a fresh copy so
    changes made by a caller cannot alter the input used for inference.
    """

    _json: bytes
    _type: Any

    def __init__(self, value: T, *, _seal: object | None = None) -> None:
        """
        Capture a sanitized snapshot; reject construction without the internal seal.
        """
        if _seal is not _SEAL:
            raise TypeError("Sanitized values must be produced by a sanitizer")
        kind = type(value)
        object.__setattr__(self, "_json", TypeAdapter(kind).dump_json(value))
        object.__setattr__(self, "_type", kind)

    @property
    def value(self) -> T:
        """
        Decode a fresh view so callers cannot mutate the stored attestation.
        """
        return cast(T, TypeAdapter(self._type).validate_json(self._json))


class Sanitizer(Protocol[T]):
    """
    Describe an async sanitizer that returns an immutable snapshot.
    """

    async def sanitize(self, value: T) -> Sanitized[T]:
        """
        Apply the local policy and return its attested result.
        """
        ...


class TextSanitizer(Protocol):
    """
    Apply one shared placeholder mapping to related text fields.
    """

    def sanitize_strings(self, texts: list[str]) -> list[str]:
        """
        Apply one placeholder mapping across the supplied ordered text fields.
        """
        ...


class ChatSanitizer(TextSanitizer, Protocol):
    """
    Sanitize message text while preserving a chat transport's JSON envelope.
    """

    def sanitize_payload(self, payload: dict[str, Any]) -> Sanitized[dict[str, Any]]:
        """
        Attest sanitized message text while retaining the transport configuration.
        """
        ...


def require_sanitized(value: Sanitized[T]) -> T:
    """
    Reject raw input before inference and return a fresh copy of the sanitized value.
    """
    if not isinstance(value, Sanitized):
        raise TypeError("Inference requires sanitized input")
    return value.value


def _attest(value: T) -> Sanitized[T]:
    """
    Seal output after a trusted local sanitizer has applied the policy.

    This helper performs no detection. Call it only after sanitizing the selected
    fields; exposing it as a caller-facing constructor would bypass that contract.
    """
    return Sanitized(value, _seal=_SEAL)
