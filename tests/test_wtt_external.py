"""
Opt-in checks against the private WTT release. Use only synthetic descriptions.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from starlette.testclient import TestClient

from llm_management.bootstrap import assemble_runtime
from llm_management.http_app import create_app
from llm_management.settings import settings
from llm_management.wtt import model
from llm_management.wtt.schemas import SafeSummaryOperation, operation_adapter
from llm_management.wtt.validation import resolve

pytestmark = pytest.mark.external
SAFE_SUMMARY_PATH = "/endpoint/wtt/safe_summary"
DATASET = "mySociety/wtt-message-synthetic-v1"
REVISION = "6fff3e823d3d5a7732cc078c2d6c76dd013dd039"


def test_validation_references_satisfy_safe_summary_contract() -> None:
    """
    Check that the packaged prompt matches the pinned examples and that the
    parser and resolver still accept the training release's reference answers.

    Replaying those answers catches overly strict validation without calling
    Granite. The live tests below exercise the model's own predictions.
    """
    from huggingface_hub import HfApi, hf_hub_download

    token = settings.huggingface_token or None
    files = HfApi(token=token).list_repo_files(
        DATASET, repo_type="dataset", revision=REVISION
    )
    paths = [name for name in files if Path(name).name == "validation.jsonl"]
    assert len(paths) == 1, "Expected one validation.jsonl in the pinned dataset"
    path = hf_hub_download(
        DATASET, paths[0], repo_type="dataset", revision=REVISION, token=token
    )
    count = 0
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            assert row["prompt"][0]["content"] == model.PROMPT
            operation = operation_adapter.validate_json(row["completion"][0]["content"])
            resolve(row["prompt"][1]["content"], operation)
            count += 1
    assert count > 0


@pytest.fixture(scope="module")
def client(external_test_run: str) -> Iterator[TestClient]:
    """
    Share one Granite deployment across the live checks and scale it down on exit.
    """
    with TestClient(create_app(assemble_runtime())) as connection:
        yield connection


def test_granite_safe_summary_and_schema(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Check the normal endpoint and force a schema-only value absent from the prompt.
    A provider ignoring the root anyOf cannot predict a fresh random marker.
    """
    response = client.post(
        SAFE_SUMMARY_PATH, json={"text": "Streetlighting", "lang": "en"}
    )
    assert response.json()["text"] == "Streetlighting"
    response = client.post(
        SAFE_SUMMARY_PATH, json={"text": "Streetlighting at 13 Ash Grove, SW1A 1AA"}
    )
    assert response.json()["text"] == "Streetlighting at <ANONYMIZED>"

    choices = []
    grammar = model.output_schema()
    for branch in grammar["anyOf"]:
        probe = "probe" + uuid4().hex
        choices.append(probe)
        branch["properties"]["op"]["enum"] = [probe]
    monkeypatch.setattr(model, "output_schema", lambda: grammar)
    original = model.parse_completion
    generated: list[str] = []

    def capture(content: bytes) -> SafeSummaryOperation:
        message = json.loads(content)["choices"][0]["message"]
        generated.append(json.loads(message["content"])["op"])
        return original(content)

    monkeypatch.setattr(model, "parse_completion", capture)
    response = client.post(SAFE_SUMMARY_PATH, json={"text": "Streetlighting"})
    assert len(generated) == 1 and generated[0] in choices
    assert response.json()["reason"] == "invalid_response"


def test_granite_summarises_long_message(client: TestClient) -> None:
    """
    A shorter summary should retain the issue stated in the opening sentence.
    """
    message = (
        "I want free school meals for every primary school child.\n\n"
        "I know you must get a lot of letters about the cost of living, and I "
        "kept putting off writing because I thought someone else would raise "
        "this. Then last week I was standing in the supermarket trying to work "
        "out what I could put in the lunch boxes that would last until Friday. "
        "It made me think about all the other parents doing the same sums.\n\n"
        "We earn just enough to miss out on help, but that doesn't mean we "
        "have money to spare. I also remember how awkward it felt at school "
        "when everyone knew which children didn't have to pay for lunch. "
        "If everyone could sit down to the same hot meal, nobody would have "
        "to feel singled out. Please raise this in Parliament and let me know "
        "whether you would vote for it."
    )
    response = client.post(SAFE_SUMMARY_PATH, json={"text": message})
    assert response.status_code == 200
    result = response.json()
    assert result["operation"] == "summary", result
    summary = result["text"]
    assert len(summary.split()) < len(message.split())
    assert "free school meals" in summary.casefold()
