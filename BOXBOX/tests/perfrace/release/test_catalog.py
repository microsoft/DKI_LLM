import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from perfrace.release.catalog import ReleaseCatalog
from perfrace.release.records import ReleaseRecord


def _record(instance: str) -> ReleaseRecord:
    return ReleaseRecord(
        schema_version=2,
        instance=instance,
        image=f"ghcr.io/example/{instance}@sha256:" + "a" * 64,
        task_artifact=f"ghcr.io/example/{instance}@sha256:" + "b" * 64,
        task_content_hash="sha256:" + "c" * 64,
        archive_digest="sha256:" + "d" * 64,
        packaged_files=3,
        published_at="2026-09-07T00:00:00Z",
    )


def test_target_update_preserves_other_targets_and_tasks(tmp_path: Path):
    catalog = ReleaseCatalog(tmp_path)
    first = _record("first--task")
    other = replace(first, image=first.image.replace("example", "example-owner"))
    second = _record("second--task")
    for record in (first, other, second):
        catalog.put(record)
    updated = replace(first, task_content_hash="sha256:" + "f" * 64)
    catalog.put(updated)
    assert catalog.read() == {
        first.instance: {first.repository: updated, other.repository: other},
        second.instance: {second.repository: second},
    }


def test_hf_destinations_are_independent_of_ghcr_and_each_other(tmp_path: Path):
    catalog = ReleaseCatalog(tmp_path)
    ghcr = _record("first--task")
    hf = replace(
        ghcr, task_artifact=f"hf://datasets/example/benchmark@{'a' * 40}/tasks/first--task.tar.gz"
    )
    other = replace(hf, task_artifact=hf.task_artifact.replace("example/", "other/"))
    for record in (ghcr, hf, other):
        catalog.put(record)
    updated = replace(hf, task_artifact=hf.task_artifact.replace("a" * 40, "b" * 40))
    catalog.put(updated)
    assert catalog.read()[ghcr.instance] == {
        ghcr.repository: ghcr,
        hf.repository: updated,
        other.repository: other,
    }


def test_concurrent_publications_do_not_lose_records(tmp_path: Path):
    records = [_record(f"project--task-{i}") for i in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda record: ReleaseCatalog(tmp_path).put(record), records))
    assert set(ReleaseCatalog(tmp_path).read()) == {r.instance for r in records}


def test_export_reads_only_canonical_catalog(tmp_path: Path):
    catalog = ReleaseCatalog(tmp_path)
    record = _record("first--task")
    catalog.put(record)
    hidden = tmp_path / ".releases"
    hidden.mkdir()
    (hidden / "first--task.json").write_text("invalid operational state")
    output = tmp_path / "export.json"
    assert catalog.export(output) == {record.instance}
    assert output.read_bytes() == catalog.path.read_bytes()
    assert json.loads(output.read_text())["instances"][record.instance][
        record.repository
    ] == asdict(record)


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": 1, "instances": {}},
        {"schema_version": 2, "instances": []},
        {
            "schema_version": 2,
            "instances": {"first--task": {"wrong": asdict(_record("first--task"))}},
        },
    ],
)
def test_invalid_catalog_is_preserved(tmp_path: Path, payload):
    catalog = ReleaseCatalog(tmp_path)
    catalog.path.parent.mkdir()
    catalog.path.write_text(json.dumps(payload))
    before = catalog.path.read_bytes()
    with pytest.raises(ValueError):
        catalog.put(_record("second--task"))
    assert catalog.path.read_bytes() == before
