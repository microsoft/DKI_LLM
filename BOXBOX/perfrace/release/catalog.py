"""The versioned catalog is the authoritative store of published snapshots."""

from __future__ import annotations

import fcntl
import json
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from perfrace.curate.report import read_text, write_text
from perfrace.release.records import ReleaseRecord

CATALOG_VERSION = 2


class ReleaseCatalog:
    """Keep one current release per task and destination repository."""

    def __init__(self, instance_root: Path):
        self.path = instance_root.expanduser().resolve() / "releases/instance-releases.json"

    def read(self) -> dict[str, dict[str, ReleaseRecord]]:
        try:
            payload = json.loads(read_text(self.path))
        except FileNotFoundError:
            return {}
        if not isinstance(payload, dict) or payload.get("schema_version") != CATALOG_VERSION:
            raise ValueError(f"release catalog must use schema_version {CATALOG_VERSION}")
        instances = payload.get("instances")
        if not isinstance(instances, dict):
            raise ValueError("release catalog instances must be a mapping")  # noqa: TRY004
        result: dict[str, dict[str, ReleaseRecord]] = {}
        for instance, targets in instances.items():
            if not isinstance(targets, dict):
                raise ValueError(f"release targets must be a mapping: {instance}")  # noqa: TRY004
            result[instance] = {}
            for repository, raw in targets.items():
                if not isinstance(raw, dict):
                    raise ValueError(f"invalid release record: {instance}, {repository}")  # noqa: TRY004
                record = ReleaseRecord(**raw)
                if (
                    record.schema_version != CATALOG_VERSION
                    or record.instance != instance
                    or record.repository != repository
                ):
                    raise ValueError(f"release record identity mismatch: {instance}, {repository}")
                result[instance][repository] = record
        return result

    def get(self, instance: str, repository: str) -> ReleaseRecord | None:
        return self.read().get(instance, {}).get(repository)

    @staticmethod
    def serialize(instances: dict[str, dict[str, ReleaseRecord]]) -> str:
        payload = {
            "schema_version": CATALOG_VERSION,
            "instances": {
                instance: {repository: asdict(record) for repository, record in targets.items()}
                for instance, targets in instances.items()
            },
        }
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fd = -1
        try:
            fd = os.open(
                ".catalog.lock",
                os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o666,
                dir_fd=directory,
            )
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("release catalog lock is not a regular file")
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            if fd >= 0:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            os.close(directory)

    def put(self, record: ReleaseRecord) -> None:
        if record.schema_version != CATALOG_VERSION:
            raise ValueError(f"release record must use schema_version {CATALOG_VERSION}")
        with self._lock():
            instances = self.read()
            instances.setdefault(record.instance, {})[record.repository] = record
            write_text(self.path, self.serialize(instances))

    def export(self, destination: Path) -> set[str]:
        """Copy the catalog without consulting private operational state."""
        destination = destination.expanduser().resolve()
        with self._lock():
            instances = self.read()
            content = self.serialize(instances)
            if destination != self.path or not self.path.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                write_text(destination, content)
            return set(instances)
