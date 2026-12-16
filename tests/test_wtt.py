"""
Exercise the complete HTTP path using synthetic descriptions and a mock Granite server.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from unittest.mock import Mock

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from starlette.testclient import TestClient

from llm_management.bootstrap import ApplicationRuntime, assemble_runtime
from llm_management.deployments.catalog import DeploymentCatalog
from llm_management.deployments.errors import LLMManagementError
from llm_management.deployments.types import DeploymentSnapshot, RunningDeployment
from llm_management.http_app import create_app
from llm_management.inference import tokenizers
from llm_management.inference.errors import ClassifierBusy
from llm_management.settings import settings
from llm_management.wtt import model

PATH = "/endpoint/wtt/safe_summary"


def completion(
    content: str = '{"op":"keep"}',
    *,
    finish: str = "stop",
    refusal: str | None = None,
    tool_calls: list[dict[str, object]] | None = None,
) -> httpx2.Response:
    """
    Build one OpenAI-compatible reply for the mock transport.
    """
    message = {"content": content, "refusal": refusal, "tool_calls": tool_calls}
    return httpx2.Response(
        200, json={"choices": [{"finish_reason": finish, "message": message}]}
    )


class GraniteServer:
    """
    Track the lease and capture outbound requests while preserving the real sanitizer.
    """

    def __init__(self, runtime: ApplicationRuntime) -> None:
        self.deployments = runtime.deployments
        self.tokenizer = Mock()
        self.tokenizer.apply_chat_template.return_value = [1]
        self.send = Mock(return_value=completion())
        self.start = Mock()
        self.state = DeploymentSnapshot(
            slug="wtt_safe_summary",
            api_key="test-key",
            deployment_url="https://example.invalid/v1",
        )
        self.leased = False

    @asynccontextmanager
    async def lease(self, slug: str) -> AsyncIterator[RunningDeployment]:
        self.start(slug)
        self.leased = True
        try:
            yield RunningDeployment(
                config=self.deployments.get_config(slug), state=self.state
            )
        finally:
            self.leased = False

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        assert self.leased
        return self.send(request)


@pytest.fixture
def server(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> GraniteServer:
    server = GraniteServer(runtime)
    monkeypatch.setattr(
        tokenizers, "load_tokenizer", Mock(return_value=server.tokenizer)
    )
    monkeypatch.setattr(runtime.deployments, "use", server.lease)
    runtime.wtt.client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(server.respond)
    )
    return server


@pytest.fixture
def client(http_app: FastAPI) -> Iterator[TestClient]:
    """
    Run the application lifespan and close the client after each request test.
    """
    with TestClient(http_app) as connection:
        yield connection


def test_mask_and_send_once(
    http_app: FastAPI,
    server: GraniteServer,
    runtime: ApplicationRuntime,
    caplog: pytest.LogCaptureFixture,
) -> None:
    text = (
        "Planning at 13 Ash Grove, SW1A 1AA. Alice Smith REF-1234 "
        "test@example.invalid 07700 900123 <PERSON_4> and Ash Grove"
    )
    expected = "Planning at <ANONYMIZED>. " + "<ANONYMIZED> " * 5 + "and <ANONYMIZED>"
    with TestClient(http_app) as client:
        response = client.post(PATH, json={"text": text})
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "operation": "keep",
        "text": expected,
        "translated": False,
        "masked": True,
        "reason": None,
    }
    assert (
        response.headers["X-WTT-Configured-Revision"]
        == "090203fdf21ab79f5e63d1dc21e30e0590712583"
    )
    server.start.assert_called_once_with("wtt_safe_summary")
    server.send.assert_called_once()
    assert not server.leased
    assert runtime.wtt.client is not None and runtime.wtt.client.is_closed
    request = server.send.call_args.args[0]
    assert request.headers["authorization"] == "Bearer test-key"
    assert str(request.url) == "https://example.invalid/v1/chat/completions"
    payload = json.loads(request.content)
    assert payload["model"] == "mySociety/wtt-message-summarizer-1b-2026-12-12"
    assert payload["temperature"] == 0 and payload["max_tokens"] == 512
    assert payload["messages"] == [
        {"role": "system", "content": model.PROMPT},
        {"role": "user", "content": expected},
    ]
    server.tokenizer.apply_chat_template.assert_called_once_with(
        payload["messages"], tokenize=True, add_generation_prompt=True, truncation=False
    )
    grammar = payload["response_format"]["json_schema"]
    assert grammar["name"] == "WttSafeSummary"
    assert grammar["strict"]
    assert len(grammar["schema"]["anyOf"]) == 3
    for planted in [
        "Alice Smith",
        "13 Ash",
        "SW1A",
        "07700",
        "REF-1234",
        "test@example",
        "<PERSON_4>",
    ]:
        assert planted not in request.content.decode()
        assert planted not in caplog.text


@pytest.mark.parametrize(
    ("text", "answer", "result"),
    [
        ("Streetlighting", {"op": "keep"}, "Streetlighting"),
        (
            "I run the only club. Save buses.",
            {"op": "edit", "text": "<ANONYMIZED> Save buses."},
            "<ANONYMIZED> Save buses.",
        ),
        (
            "Please help me get the bus service back",
            {"op": "summary", "text": "I want buses back"},
            "I want buses back",
        ),
    ],
)
def test_operations(
    client: TestClient,
    server: GraniteServer,
    text: str,
    answer: dict[str, str],
    result: str,
) -> None:
    server.send.return_value = completion(json.dumps(answer))
    response = client.post(PATH, json={"text": text, "lang": "en"})
    assert response.json()["text"] == result
    assert response.json()["operation"] == answer["op"]
    assert response.json()["masked"] == ("<ANONYMIZED>" in result)


@pytest.mark.parametrize(
    ("text", "lang", "reason"),
    [
        ("Goleuadau 9 Heol Cymru CF10 1AA", "cy", "translation_unavailable"),
        ("Bonjour", "fr", "unsupported_language"),
        ("  ", "en", "invalid_input"),
        ("<|end_of_text|>", "en", "invalid_input"),
        ("test@example.invalid", "en", "masking"),
        ("Contact me at 07700 900123", "en", "masking"),
        ("Topic <UNKNOWN_1>", "en", "masking"),
    ],
)
def test_review_before_inference(
    client: TestClient, server: GraniteServer, text: str, lang: str, reason: str
) -> None:
    result = client.post(PATH, json={"text": text, "lang": lang}).json()
    assert result["status"] == "review" and result["reason"] == reason
    assert result["text"] is None
    server.start.assert_not_called()
    server.send.assert_not_called()


def test_configured_prompt_cutoff(
    client: TestClient, server: GraniteServer, runtime: ApplicationRuntime
) -> None:
    """
    Accept the configured limit and withhold longer prompts before inference.
    """
    assert runtime.wtt.resources is not None
    limit = runtime.wtt.resources.max_prompt_tokens
    server.tokenizer.apply_chat_template.return_value = [1] * (limit + 1)
    result = client.post(PATH, json={"text": "Buses on Ash Grove"}).json()
    assert result["reason"] == "overlength" and result["masked"]
    assert result["text"] is None
    server.start.assert_not_called()

    server.tokenizer.apply_chat_template.return_value = [1] * limit
    result = client.post(PATH, json={"text": "Buses on Ash Grove"}).json()
    assert result["status"] == "ok"
    server.start.assert_called_once_with("wtt_safe_summary")


def test_missing_attestation_blocks_inference(
    runtime: ApplicationRuntime,
    client: TestClient,
    server: GraniteServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime.sanitizer(), "sanitize_text", lambda text: text)
    result = client.post(PATH, json={"text": "Secret subject"}).json()
    assert result["reason"] == "masking" and result["text"] is None
    server.start.assert_not_called()
    server.send.assert_not_called()


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (completion("invalid"), "invalid_response"),
        (completion("{}"), "invalid_response"),
        (completion('{"text":"Missing operation"}'), "invalid_response"),
        (completion('{"op":"keep","text":"invented"}'), "invalid_response"),
        (completion(finish="length"), "invalid_response"),
        (completion(refusal="refused"), "invalid_response"),
        (completion(tool_calls=[{}]), "invalid_response"),
        (httpx2.Response(200, content=b"invalid"), "invalid_response"),
        (httpx2.Response(500, text="Secret subject"), "inference"),
        (
            httpx2.Response(307, headers={"location": "https://other.invalid"}),
            "inference",
        ),
        (httpx2.ReadTimeout("Secret subject"), "inference"),
        (completion('{"op":"edit","text":"Different words"}'), "unsafe_output"),
        (completion('{"op":"summary","text":"REF-4321"}'), "unsafe_output"),
        (completion('{"op":"summary","text":"22 children"}'), "unsafe_output"),
        (completion('{"op":"summary","text":"<ANONYMIZED>"}'), "unsafe_output"),
    ],
)
def test_withhold_failures(
    client: TestClient,
    server: GraniteServer,
    reply: httpx2.Response | httpx2.HTTPError,
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if isinstance(reply, Exception):
        server.send.side_effect = reply
    else:
        server.send.return_value = reply
    response = client.post(PATH, json={"text": "Secret subject about buses"})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "review" and result["text"] is None
    assert result["reason"] == reason
    assert "Secret subject" not in response.text + caplog.text
    server.send.assert_called_once()
    assert not server.leased


def test_reject_insecure_transport(client: TestClient, server: GraniteServer) -> None:
    server.state.deployment_url = "http://example.invalid/v1"
    result = client.post(PATH, json={"text": "Streetlighting"}).json()
    assert result["reason"] == "inference" and result["text"] is None
    server.send.assert_not_called()


@pytest.mark.parametrize("path", [PATH, "/mock" + PATH])
def test_auth_and_redacted_validation(
    client: TestClient,
    server: GraniteServer,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    monkeypatch.setattr(settings, "auth_tokens", {"test": "secret"})
    assert client.post(path, json={"text": "Streetlighting"}).status_code == 401
    client.headers["authorization"] = "Bearer secret"
    for body in [
        {"text": "Secret subject", "already_sanitized": True},
        {"text": "Secret subject", "model": "test"},
        {"text": "Secret subject", "lang": 42},
        {"text": ["Secret subject"]},
        {"text": "Secret subject" * 2000},
        {"text": ""},
    ]:
        response = client.post(path, json=body)
        assert response.status_code == 422
        assert "Secret subject" not in response.text
    server.start.assert_not_called()


def test_mock_does_not_echo_input(client: TestClient, server: GraniteServer) -> None:
    response = client.post("/mock" + PATH, json={"text": "Secret subject"})
    assert response.json()["text"] == "Streetlighting"
    welsh = client.post("/mock" + PATH, json={"text": "Goleuadau", "lang": "cy"})
    assert welsh.json()["reason"] == "translation_unavailable"
    server.start.assert_not_called()


def test_authenticated_proxy_forwards_wtt_prompt_unchanged(
    http_app: FastAPI, server: GraniteServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Direct model tests use the ordinary proxy without the safe summary pipeline.
    """
    monkeypatch.setattr(settings, "auth_tokens", {"test": "client-key"})
    client_class = httpx2.AsyncClient
    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        lambda **kwargs: client_class(
            transport=httpx2.MockTransport(server.respond), **kwargs
        ),
    )
    path = "/deployments/wtt_safe_summary/v1/chat/completions"
    payload = {
        "model": server.deployments.get_config("wtt_safe_summary").model,
        "messages": [{"role": "user", "content": "Streetlighting at 13 Ash Grove"}],
    }
    with TestClient(http_app) as client:
        assert client.post(path, json=payload).status_code == 401
        server.start.assert_not_called()
        response = client.post(
            path, json=payload, headers={"Authorization": "Bearer client-key"}
        )

    assert response.status_code == 200
    assert response.json() == server.send.return_value.json()
    server.start.assert_called_once_with("wtt_safe_summary")
    server.send.assert_called_once()
    request = server.send.call_args.args[0]
    assert json.loads(request.content) == payload
    assert request.headers["authorization"] == "Bearer test-key"
    server.tokenizer.apply_chat_template.assert_not_called()


def test_checkpoint_pairing(runtime: ApplicationRuntime) -> None:
    data = runtime.deployments.catalog.model_dump()
    data["wtt"]["tokenizer"] = "question_extractor_tokenizer"
    with pytest.raises(ValidationError, match="share a checkpoint"):
        DeploymentCatalog.model_validate(data)


def test_contact_only_before_name_recognition(
    client: TestClient,
    server: GraniteServer,
    runtime: ApplicationRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    An English recognizer can hide the word Email and leave only the words me at.
    """
    analyzer = Mock()
    monkeypatch.setattr(runtime.sanitizer(), "sanitize_text", analyzer)
    result = client.post(PATH, json={"text": "Email me at test@example.invalid"}).json()
    assert result["status"] == "review" and result["text"] is None
    analyzer.assert_not_called()
    server.start.assert_not_called()


def test_offline_tokenizer_uses_registered_checkpoint(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Warm-up and inference reuse the same pinned tokenizer without network access.
    """
    load = Mock(return_value=object())
    snapshot = Mock(return_value="/synthetic/wtt")
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", load)
    assert runtime.wtt.resources is not None
    guard = runtime.wtt.resources.tokenizer()
    assert guard is runtime.deployments.resolve_resource("wtt_safe_summary_tokenizer")
    guard.warmup()
    guard.warmup()
    snapshot.assert_called_once()
    assert (
        snapshot.call_args.args[0] == "mySociety/wtt-message-summarizer-1b-2026-12-12"
    )
    assert snapshot.call_args.kwargs["revision"] == runtime.wtt.resources.revision
    load.assert_called_once_with(
        "/synthetic/wtt", local_files_only=True, fix_mistral_regex=False
    )
    assert guard.release()


def test_routes_share_contract(http_app: FastAPI) -> None:
    paths = http_app.openapi()["paths"]
    live, mock = paths[PATH]["post"], paths["/mock" + PATH]["post"]
    assert live["requestBody"] == mock["requestBody"]
    request_schema = live["requestBody"]["content"]["application/json"]["schema"]
    assert request_schema["$ref"] == "#/components/schemas/SafeSummaryRequest"
    for route in (live, mock):
        schema = route["responses"]["200"]["content"]["application/json"]["schema"]
        assert schema["discriminator"] == {
            "propertyName": "status",
            "mapping": {
                "ok": "#/components/schemas/SafeSummarySuccess",
                "review": "#/components/schemas/SafeSummaryReview",
            },
        }
    assert live["tags"] == ["WriteToThem endpoints"]
    assert mock["tags"] == ["Mocks"]


def test_catalog_without_wtt() -> None:
    with TestClient(create_app(assemble_runtime(DeploymentCatalog()))) as client:
        response = client.post(PATH, json={"text": "Streetlighting"})
    assert response.json()["reason"] == "configuration"
    assert response.json()["text"] is None
    assert "X-WTT-Configured-Revision" not in response.headers


def test_tokenizer_failure_preserves_masking_state(
    client: TestClient, server: GraniteServer
) -> None:
    server.tokenizer.apply_chat_template.side_effect = OSError("Private detail")
    response = client.post(PATH, json={"text": "Buses on Ash Grove"})
    result = response.json()
    assert result["masked"] and result["reason"] == "length"
    assert result["text"] is None
    assert "Private detail" not in response.text
    server.start.assert_not_called()


def test_tokenizer_busy_preserves_admission_response(
    client: TestClient, server: GraniteServer
) -> None:
    server.tokenizer.apply_chat_template.side_effect = ClassifierBusy()
    response = client.post(PATH, json={"text": "Buses"})
    assert response.status_code == 429
    server.start.assert_not_called()


def test_deployment_error_withholds_details(
    client: TestClient, server: GraniteServer
) -> None:
    server.start.side_effect = LLMManagementError("Private detail")
    response = client.post(PATH, json={"text": "Buses on Ash Grove"})
    assert response.json()["reason"] == "inference"
    assert response.json()["masked"]
    assert "Private detail" not in response.text
    server.send.assert_not_called()
