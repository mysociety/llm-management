"""
Deferred WTT resource bindings for a single application runtime.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, Self

from ..deployments import resource_types
from ..deployments.catalog import DeploymentCatalog
from ..deployments.local_config import ChatTokenizerDeployment
from ..inference.providers import ResourceProviders
from ..inference.resources import LocalResource
from ..inference.tokenizers import ChatTokenizer
from ..sanitization import PresidioSanitizer


class WTTResources(NamedTuple):
    """
    Bind the deployment, checkpoint and prompt budget to one tokenizer provider.
    """

    deployment: str
    revision: str
    max_prompt_tokens: int
    sanitizer: Callable[[], PresidioSanitizer]
    tokenizer: Callable[[], LocalResource[ChatTokenizer]]

    @classmethod
    def from_config(
        cls,
        catalog: DeploymentCatalog,
        providers: ResourceProviders,
        sanitizer: Callable[[], PresidioSanitizer],
    ) -> Self | None:
        """
        Support catalogs without WTT. Assembly never loads the NLP models.
        """
        if catalog.wtt is None:
            return None
        local = catalog.local.get(catalog.wtt.tokenizer, ChatTokenizerDeployment)
        return cls(
            deployment=catalog.wtt.deployment,
            revision=catalog.model[local.model_ref].revision,
            max_prompt_tokens=local.max_tokens,
            sanitizer=sanitizer,
            tokenizer=providers.provider(
                resource_types.CHAT_TOKENIZER, lambda: local.slug
            ),
        )
