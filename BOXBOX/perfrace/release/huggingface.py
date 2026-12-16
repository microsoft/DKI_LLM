"""Task archives stored in a Hugging Face Dataset repository."""

from __future__ import annotations

import re
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import validate_repo_id

from perfrace.curate.report import INSTANCE_ID_PATTERN

from .archive import TaskArchive

_COMMIT = re.compile(r"[0-9a-f]{40}")


class HfTaskPackages:
    """Pin each archive to the commit returned by its upload."""

    def __init__(self, dataset: str, *, api: HfApi | None = None) -> None:
        validate_repo_id(dataset)
        if dataset.count("/") != 1:
            raise ValueError("HF dataset must be <user-or-org>/<dataset>")
        self.dataset = dataset
        self.api = api or HfApi()

    def preflight(self) -> None:
        """Require an existing Dataset repository with write access."""
        self.api.auth_check(repo_id=self.dataset, repo_type="dataset", write=True)

    def publish(
        self,
        *,
        archive: TaskArchive,
        image_reference: str,
        instance_id: str,
        published_at: str,
    ) -> str:
        if INSTANCE_ID_PATTERN.fullmatch(instance_id) is None:
            raise ValueError(f"invalid instance ID: {instance_id}")
        filename = f"tasks/{instance_id}.tar.gz"
        commit = self.api.upload_file(
            repo_id=self.dataset,
            repo_type="dataset",
            path_or_fileobj=archive.path,
            path_in_repo=filename,
            commit_message=f"Publish {instance_id}",
        )
        if _COMMIT.fullmatch(commit.oid) is None:
            raise RuntimeError("HF upload did not return an immutable commit ID")
        return f"hf://datasets/{self.dataset}@{commit.oid}/{filename}"

    def pull(self, reference: str, destination: Path, *, image_reference: str) -> Path:
        prefix = f"hf://datasets/{self.dataset}@"
        if not reference.startswith(prefix):
            raise ValueError("HF task reference does not match the configured dataset")
        revision, separator, filename = reference[len(prefix) :].partition("/")
        if not separator or _COMMIT.fullmatch(revision) is None:
            raise ValueError("HF task reference must pin an immutable commit ID")
        if (
            not filename.startswith("tasks/")
            or not filename.endswith(".tar.gz")
            or INSTANCE_ID_PATTERN.fullmatch(filename[len("tasks/") : -len(".tar.gz")]) is None
        ):
            raise ValueError("invalid HF task archive path")
        downloaded = self.api.hf_hub_download(
            repo_id=self.dataset,
            repo_type="dataset",
            filename=filename,
            revision=revision,
            local_dir=destination,
            force_download=True,
        )
        return Path(downloaded)
