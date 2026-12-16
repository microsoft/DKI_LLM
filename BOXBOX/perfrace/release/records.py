"""Immutable snapshot identities recorded in the benchmark's release catalog."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReleaseRecord:
    schema_version: int
    instance: str
    image: str
    task_artifact: str
    task_content_hash: str
    archive_digest: str
    packaged_files: int
    published_at: str
    source_content_hash: str | None = None
    local_image_id: str | None = None
    image_size_bytes: int | None = None

    @property
    def repository(self) -> str:
        """The package destination whose current release this record replaces."""
        if self.task_artifact.startswith("hf://datasets/"):
            return self.task_artifact.split("@", 1)[0]
        return self.image.rsplit("@", 1)[0]
