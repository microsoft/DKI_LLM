"""Storage boundary for immutable task packages."""

from pathlib import Path
from typing import Protocol

from .archive import TaskArchive
from .oci import ARTIFACT_TYPE, OrasClient


class TaskPackageStore(Protocol):
    """Publish and retrieve a package independently of its image build."""

    def preflight(self) -> None: ...

    def publish(
        self,
        *,
        archive: TaskArchive,
        image_reference: str,
        instance_id: str,
        published_at: str,
    ) -> str: ...

    def pull(self, reference: str, destination: Path, *, image_reference: str) -> Path: ...


class GhcrTaskPackages:
    """Store task archives as OCI artifacts attached to their GHCR images."""

    def __init__(self, oras: OrasClient) -> None:
        self.oras = oras

    def preflight(self) -> None:
        self.oras.preflight()

    def publish(
        self,
        *,
        archive: TaskArchive,
        image_reference: str,
        instance_id: str,
        published_at: str,
    ) -> str:
        artifact = self.oras.attach_task(
            image_reference=image_reference,
            archive_path=archive.path,
            instance_id=instance_id,
            content_hash=archive.content_hash,
            created_at=published_at,
        )
        return artifact.reference

    def pull(self, reference: str, destination: Path, *, image_reference: str) -> Path:
        manifest = self.oras.fetch_manifest(reference)
        if manifest.get("artifactType") != ARTIFACT_TYPE:
            raise ValueError("published task artifact has the wrong artifactType")
        subject = manifest.get("subject")
        subject_digest = subject.get("digest") if isinstance(subject, dict) else None
        if subject_digest != image_reference.rsplit("@", 1)[1]:
            raise ValueError("published task artifact does not reference the image digest")
        return self.oras.pull(reference, destination)
