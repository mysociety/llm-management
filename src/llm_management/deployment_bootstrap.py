"""
Assemble deployment management without importing application features.
"""

from __future__ import annotations

from typing import NamedTuple

from .deployments.activity import DeploymentActivityTracker
from .deployments.catalog import DeploymentCatalog
from .deployments.management import DeploymentManagement
from .deployments.service import DeploymentService
from .deployments.status import DeploymentStatusCache
from .inference.providers import ResourceProviders
from .inference.resources import ResourceRegistry
from .settings import settings


class DeploymentAssembly(NamedTuple):
    """
    Cold deployment dependencies shared by management and feature assembly.

    The service owns the registry and remote state. Providers retain local owners
    created through that registry; both management warm-up and feature inference
    therefore reach the same application-owned objects. Management interprets commands
    using this service; the service has no dependency on that interface.
    """

    service: DeploymentService
    providers: ResourceProviders
    management: DeploymentManagement


def assemble_deployments(
    catalog: DeploymentCatalog | None = None,
    registry: ResourceRegistry | None = None,
) -> DeploymentAssembly:
    """
    Assemble deployment management without constructing any feature pipelines.

    Register deferred local factories and create separate status and activity stores.
    No owner, model, backend controller or background task is created here.
    """
    catalog = catalog if catalog is not None else DeploymentCatalog.load()
    registry = registry if registry is not None else ResourceRegistry()
    providers = ResourceProviders(catalog=catalog, registry=registry)
    status = DeploymentStatusCache()
    activity = DeploymentActivityTracker()
    service = DeploymentService(
        catalog,
        resources=registry,
        status=status,
        activity=activity,
        cpu_idle_seconds=settings.cpu_idle_timeout_minutes * 60,
    )
    return DeploymentAssembly(
        service=service, providers=providers, management=DeploymentManagement(service)
    )
