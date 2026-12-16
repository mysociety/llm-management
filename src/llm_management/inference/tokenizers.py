"""
Pinned chat tokenizers shared by local prompt preparation and deployment warm-up.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from typing import TYPE_CHECKING, Protocol

from ..deployments.local_config import (
    ChatTokenizerDeployment,
    ResponseTokenizerDeployment,
)
from ..settings import settings
from .resources import LocalResource, ResourceRegistry

if TYPE_CHECKING:
    from ..deployments.catalog import DeploymentCatalog, ModelCheckpoint


class ChatTokenizer(Protocol):
    """
    Only the trained chat template and its token IDs are needed for prompt budgets.
    """

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        truncation: bool,
        enable_thinking: bool = ...,
    ) -> list[int]: ...


def load_tokenizer(
    checkpoint: ModelCheckpoint, *, additional_templates: bool
) -> ChatTokenizer:
    """
    Download tokenizer assets with explicit authentication, then load locally
    to avoid further Hub requests without the configured credential.
    """
    from huggingface_hub import snapshot_download
    from transformers.models.auto.tokenization_auto import AutoTokenizer

    patterns = [
        "config.json",
        "tokenizer*",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ]
    if additional_templates:
        patterns.append("additional_chat_templates/*.jinja")
    snapshot = snapshot_download(
        checkpoint.repo,
        revision=checkpoint.revision,
        token=settings.huggingface_token or None,
        cache_dir=settings.classifier_cache_dir,
        allow_patterns=patterns,
    )
    return AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, fix_mistral_regex=False
    )


def tokenizer_resource(
    config: ChatTokenizerDeployment | ResponseTokenizerDeployment,
    *,
    catalog: DeploymentCatalog,
    registry: ResourceRegistry,
) -> LocalResource[ChatTokenizer]:
    """
    Give each registered slug its own lazy tokenizer. Releasing the guard clears
    only that tokenizer, including when several slugs share a checkpoint.
    """

    @cache
    def load() -> ChatTokenizer:
        return load_tokenizer(
            catalog.model[config.model_ref],
            additional_templates=isinstance(config, ChatTokenizerDeployment),
        )

    return registry.register(LocalResource(config.slug, load, load.cache_clear))


def count_prompt_tokens(
    tokenizer: LocalResource[ChatTokenizer],
    messages: Sequence[Mapping[str, object]],
    *,
    enable_thinking: bool | None = None,
) -> int:
    """
    Count the full generation prompt under a worker-thread lease. Omit the
    thinking option unless the caller's trained template explicitly sets it.
    """
    options = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    with tokenizer.use():
        tokens = tokenizer.warmup().apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            truncation=False,
            **options,
        )
    return len(tokens)
