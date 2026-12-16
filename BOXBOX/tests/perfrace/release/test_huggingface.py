from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from perfrace.release.archive import extract_task_archive
from perfrace.release.huggingface import HfTaskPackages
from perfrace.release.publisher import InstanceValidationError

from .test_publisher import IMAGE_REFERENCE, REPOSITORY, _publisher


class FakeHfApi:
    def __init__(self):
        self.archives = {}
        self.auth_requests = []
        self.download_requests = []

    def auth_check(self, **kwargs):
        self.auth_requests.append(kwargs)

    def upload_file(self, **kwargs):
        revision = f"{len(self.archives) + 1:040x}"
        self.archives[(kwargs["repo_id"], revision, kwargs["path_in_repo"])] = Path(
            kwargs["path_or_fileobj"]
        ).read_bytes()
        assert kwargs["repo_type"] == "dataset"
        return SimpleNamespace(oid=revision)

    def hf_hub_download(self, **kwargs):
        self.download_requests.append(kwargs)
        data = self.archives[(kwargs["repo_id"], kwargs["revision"], kwargs["filename"])]
        target = Path(kwargs["local_dir"]) / kwargs["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return str(target)


def test_hf_publish_preserves_ghcr_release_and_development_files(tmp_path):
    instance, publisher = _publisher(tmp_path)
    (instance / "data").mkdir()
    (instance / "data/audit.json").write_text('{"checked": true}\n')
    original = {p: p.read_bytes() for p in instance.rglob("*") if p.is_file()}
    ghcr = publisher.publish(instance, repository=REPOSITORY)

    api = FakeHfApi()
    publisher.packages = HfTaskPackages("Example/benchmark", api=api)
    first = publisher.publish(instance, repository=REPOSITORY)
    changed = instance / "environment/workspace/project/source.txt"
    changed.write_text("updated source\n")
    second = publisher.publish(instance, repository=REPOSITORY)

    assert first.task_artifact == (
        f"hf://datasets/Example/benchmark@{1:040x}/tasks/{instance.name}.tar.gz"
    )
    assert first.image == second.image == ghcr.image == IMAGE_REFERENCE
    assert first.task_artifact != second.task_artifact
    assert first.source_content_hash != second.source_content_hash
    assert publisher.catalog.get(instance.name, REPOSITORY) == ghcr
    assert publisher.catalog.get(instance.name, "hf://datasets/Example/benchmark") == second
    assert (
        api.auth_requests
        == [{"repo_id": "Example/benchmark", "repo_type": "dataset", "write": True}] * 2
    )
    assert api.download_requests[0]["revision"] == f"{1:040x}"
    assert api.download_requests[0]["force_download"] is True
    assert api.download_requests[0]["repo_type"] == "dataset"
    assert all(p == changed or p.read_bytes() == data for p, data in original.items())

    pulled = publisher.packages.pull(
        first.task_artifact, tmp_path / "pinned-download", image_reference=first.image
    )
    extracted = tmp_path / "extracted"
    extract_task_archive(pulled, extracted)
    assert (extracted / "environment/workspace/project/source.txt").read_text() == "source\n"
    assert (extracted / "data/audit.json").read_text() == '{"checked": true}\n'
    assert (
        tomllib.loads((extracted / "task.toml").read_text())["environment"]["docker_image"]
        == IMAGE_REFERENCE
    )


@pytest.mark.parametrize("failure", ["auth_check", "upload_file", "hf_hub_download"])
def test_hf_failure_preserves_previous_record_and_source(tmp_path, monkeypatch, failure):
    api = FakeHfApi()
    instance, publisher = _publisher(
        tmp_path, packages=HfTaskPackages("example/benchmark", api=api)
    )
    publisher.publish(instance, repository=REPOSITORY)
    before = publisher.catalog.path.read_bytes()
    original = {p: p.read_bytes() for p in instance.rglob("*") if p.is_file()}
    builds = len(publisher.docker.build_contexts)

    def fail(**kwargs):
        raise OSError("HF request failed")

    monkeypatch.setattr(api, failure, fail)
    with pytest.raises(OSError, match="HF request failed"):
        publisher.publish(instance, repository=REPOSITORY)
    assert publisher.catalog.path.read_bytes() == before
    assert all(p.read_bytes() == data for p, data in original.items())
    if failure == "auth_check":
        assert len(publisher.docker.build_contexts) == builds


def test_corrupt_hf_download_does_not_record_release(tmp_path, monkeypatch):
    api = FakeHfApi()
    instance, publisher = _publisher(
        tmp_path, packages=HfTaskPackages("example/benchmark", api=api)
    )
    download = api.hf_hub_download

    def corrupt(**kwargs):
        path = Path(download(**kwargs))
        path.write_bytes(path.read_bytes() + b"corrupted")
        return str(path)

    monkeypatch.setattr(api, "hf_hub_download", corrupt)
    with pytest.raises(InstanceValidationError, match="digest"):
        publisher.publish(instance, repository=REPOSITORY)
    assert not publisher.catalog.path.exists()


def test_hf_upload_requires_immutable_commit(tmp_path, monkeypatch):
    api = FakeHfApi()
    instance, publisher = _publisher(
        tmp_path, packages=HfTaskPackages("example/benchmark", api=api)
    )
    monkeypatch.setattr(api, "upload_file", lambda **kwargs: SimpleNamespace(oid="main"))
    with pytest.raises(RuntimeError, match="immutable commit"):
        publisher.publish(instance, repository=REPOSITORY)
    assert not publisher.catalog.path.exists()


@pytest.mark.parametrize("dataset", ["benchmark", "a/b/c", "../benchmark", "hf://datasets/a/b"])
def test_invalid_dataset_is_rejected(dataset):
    with pytest.raises(ValueError):
        HfTaskPackages(dataset, api=FakeHfApi())


@pytest.mark.parametrize(
    "reference",
    [
        f"hf://datasets/other/benchmark@{'a' * 40}/tasks/project--task.tar.gz",
        "hf://datasets/example/benchmark@main/tasks/project--task.tar.gz",
        f"hf://datasets/example/benchmark@{'a' * 40}/tasks/../../outside.tar.gz",
    ],
)
def test_invalid_hf_reference_is_rejected_before_download(tmp_path, reference):
    api = FakeHfApi()
    packages = HfTaskPackages("example/benchmark", api=api)
    with pytest.raises(ValueError):
        packages.pull(reference, tmp_path, image_reference=IMAGE_REFERENCE)
    assert not api.download_requests
