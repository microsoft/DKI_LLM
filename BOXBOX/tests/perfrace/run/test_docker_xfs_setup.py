"""Installer safety and generated service contracts; no privileged operations."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from perfrace.run.scripts import setup_docker_xfs as setup


@pytest.fixture
def config(tmp_path):
    return {
        "storage_dir": str(tmp_path / "storage"),
        "size_gib": 32,
        "user": "operator",
        "uplink": "192.168.239.0/30",
        "pool": "172.30.0.0/16",
    }


@pytest.fixture
def installation(tmp_path, monkeypatch, config):
    for name, path in {
        "CONFIG": tmp_path / "etc/perfrace-docker",
        "HELPER": tmp_path / "libexec/helper.py",
        "SYSTEMD_UNITS": tmp_path / "systemd",
        "NETNS_CONFIG": tmp_path / "netns",
    }.items():
        monkeypatch.setattr(setup, name, path)
        path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(setup, "GIB", 1024)
    monkeypatch.setattr(setup, "preflight", lambda config: ["10.0.0.53"])
    monkeypatch.setattr(setup.shutil, "which", lambda tool: "/usr/bin/" + tool)
    calls = []

    def run(*args, **kwargs):
        calls.append(tuple(map(str, args)))
        return SimpleNamespace(
            stdout="test-storage-mnt.mount\n" if args[0] == "systemd-escape" else "",
            returncode=0,
        )

    monkeypatch.setattr(setup, "run", run)
    monkeypatch.setattr(setup, "verify", lambda cfg: calls.append(("verify",)))
    return calls, config


def test_daemon_has_private_storage_runtime_socket_and_host_gateway(config):
    daemon = setup.daemon_config(config)
    assert daemon["hosts"] == [setup.SOCKET]
    assert daemon["data-root"] == config["storage_dir"] + "/mnt/docker"
    assert daemon["exec-root"] == "/run/perfrace-docker/exec"
    assert daemon["pidfile"] == "/run/perfrace-docker/dockerd.pid"
    assert daemon["storage-driver"] == "overlay2"
    assert daemon["features"]["containerd-snapshotter"] is False
    assert daemon["host-gateway-ips"] == ["192.168.239.1"]
    assert "containerd" not in daemon  # Managed runtime; the unit hides the host socket.


@pytest.mark.parametrize(
    "key,value",
    [
        ("uplink", "192.168.239.0/24"),
        ("pool", "172.30.0.0/24"),
        ("uplink", "172.30.0.0/30"),
    ],
)
def test_invalid_or_overlapping_networks_rejected(config, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        setup.daemon_config(config)


def test_services_require_quota_mount_and_private_network(config):
    units = setup.unit_files(config, "test.mount")
    mount = units["test.mount"]
    assert "What=" + config["storage_dir"] + "/docker.xfs" in mount
    assert "Type=xfs\nOptions=loop,pquota" in mount
    daemon = units[setup.SERVICE]
    assert "BindsTo=test.mount " + setup.NETWORK_SERVICE in daemon
    assert "NetworkNamespacePath=/run/netns/perfrace-docker" in daemon
    assert "netns exec" not in daemon
    assert "resolv.conf:/etc/resolv.conf" in daemon
    assert "-M /sys/fs/cgroup -t cgroup2" in daemon
    assert " -t xfs -O prjquota" in daemon
    assert "/etc/docker/daemon.json" not in daemon
    assert "ExecStopPost=" in units[setup.NETWORK_SERVICE]


def test_containerd_shim_runtime_is_private_and_writable(config):
    daemon = setup.unit_files(config, "test.mount")[setup.SERVICE]
    mounts = [
        mount
        for line in daemon.splitlines()
        if line.startswith("TemporaryFileSystem=")
        for mount in line.split("=", 1)[1].split()
    ]
    runtime = [mount for mount in mounts if mount.split(":", 1)[0] == "/run/containerd"]
    assert len(runtime) == 1  # Hide the host socket without sharing its runtime directory.
    options = runtime[0].partition(":")[2].split(",")
    assert "rw" in options
    assert "ro" not in options
    assert "-M /run/containerd -t tmpfs -O rw" in daemon


def test_exclusive_write_preserves_existing_file_and_symlink(tmp_path):
    target = tmp_path / "target"
    target.write_text("existing data")
    alias = tmp_path / "alias"
    alias.symlink_to(target)
    for path in (target, alias):
        with pytest.raises(FileExistsError):
            setup.write(path, "replacement")
    assert target.read_text() == "existing data"


def test_install_formats_only_new_image_and_rechecks_on_repeat(installation):
    calls, config = installation
    original = dict(config)
    setup.install(config)
    formats = [c for c in calls if c[0] == "mkfs.xfs"]
    assert formats == [
        ("mkfs.xfs", "-q", "-n", "ftype=1", original["storage_dir"] + "/docker.xfs")
    ]
    assert all("-f" not in c for c in formats)
    assert ("systemctl", "enable", "--now", setup.SERVICE) in calls
    assert not any("docker.service" in c for c in calls)
    assert json.loads((setup.CONFIG / "setup.json").read_text())["installed"]
    count = len(calls)
    setup.install(original)
    assert calls[count:] == [("verify",)]


def test_conflicting_install_is_not_modified(installation):
    calls, config = installation
    setup.install(config)
    before = (setup.CONFIG / "setup.json").read_bytes()
    calls.clear()
    with pytest.raises(ValueError, match="differs"):
        setup.install({**config, "size_gib": 64})
    assert not calls
    assert (setup.CONFIG / "setup.json").read_bytes() == before


def test_failed_provisioning_is_preserved_without_automatic_reformat(installation, monkeypatch):
    calls, config = installation
    delegate = setup.run

    def fail_format(*args, **kwargs):
        if args[0] == "mkfs.xfs":
            raise subprocess.CalledProcessError(1, args)
        return delegate(*args, **kwargs)

    monkeypatch.setattr(setup, "run", fail_format)
    with pytest.raises(subprocess.CalledProcessError):
        setup.install(config)
    assert "installed" not in json.loads((setup.CONFIG / "setup.json").read_text())
    calls.clear()
    with pytest.raises(ValueError, match="incomplete"):
        setup.install(config)
    assert not calls


def test_service_repair_preserves_storage_and_other_units(installation, monkeypatch):
    calls, config = installation
    setup.install(config)
    image = setup.Path(config["storage_dir"]) / "docker.xfs"
    original_image = image.read_bytes()
    network = setup.SYSTEMD_UNITS / setup.NETWORK_SERVICE
    original_network = network.read_bytes()
    delegate = setup.run

    def run(*args, **kwargs):
        result = delegate(*args, **kwargs)
        if args[:2] == ("systemctl", "show"):
            result.stdout = "failed\n"
        return result

    monkeypatch.setattr(setup, "run", run)
    calls.clear()
    setup.repair_service()
    assert image.read_bytes() == original_image
    assert network.read_bytes() == original_network
    assert not any(c[0] in {"mkfs.xfs", "ip", "iptables", "apt-get"} for c in calls)
    assert ("systemctl", "start", setup.SERVICE) in calls
    assert calls[-1] == ("verify",)
    assert len(list(setup.CONFIG.glob("service-backup-*"))) == 1


@pytest.mark.parametrize("state", ["active", "activating", "deactivating"])
def test_service_repair_refuses_live_service(installation, monkeypatch, state):
    _calls, config = installation
    setup.install(config)
    service = setup.SYSTEMD_UNITS / setup.SERVICE
    original = service.read_bytes()
    monkeypatch.setattr(
        setup, "run", lambda *args, **kwargs: SimpleNamespace(stdout=state + "\n")
    )
    with pytest.raises(ValueError, match="finish its runs"):
        setup.repair_service()
    assert service.read_bytes() == original
    assert not list(setup.CONFIG.glob("service-backup-*"))


def test_service_repair_refuses_customized_config(installation):
    calls, config = installation
    setup.install(config)
    path = setup.CONFIG / "daemon.json"
    data = json.loads(path.read_text())
    data["data-root"] = "/another/docker"
    path.write_text(json.dumps(data))
    calls.clear()
    with pytest.raises(ValueError, match="customized"):
        setup.repair_service()
    assert not calls


@pytest.mark.parametrize("failure", ["findmnt", "start"])
def test_service_repair_failure_does_not_claim_completion(installation, monkeypatch, failure):
    calls, config = installation
    setup.install(config)
    state = setup.CONFIG / "setup.json"
    state.write_text(json.dumps({**config, "installed": False}))
    service = setup.SYSTEMD_UNITS / setup.SERVICE
    previous = service.read_bytes()
    delegate = setup.run

    def run(*args, **kwargs):
        if args[0] == failure or args[:2] == ("systemctl", failure):
            raise subprocess.CalledProcessError(1, args)
        result = delegate(*args, **kwargs)
        if args[:2] == ("systemctl", "show"):
            result.stdout = "failed\n"
        return result

    monkeypatch.setattr(setup, "run", run)
    calls.clear()
    with pytest.raises(subprocess.CalledProcessError):
        setup.repair_service()
    assert json.loads(state.read_text())["installed"] is False
    assert ("verify",) not in calls
    if failure == "findmnt":
        assert service.read_bytes() == previous
        assert not list(setup.CONFIG.glob("service-backup-*"))


def test_network_cleanup_never_flushes_shared_firewall_chains(monkeypatch):
    calls = []
    monkeypatch.setattr(setup, "run", lambda *args, **kwargs: calls.append(args))
    setup.network_down()
    for command in calls:
        if command[0] == "iptables" and ("-F" in command or "-X" in command):
            assert command[-1] in {setup.FORWARD_CHAIN, setup.NAT_CHAIN}
        assert "docker0" not in command
        assert "DOCKER" not in command
    assert ("ip", "link", "del", setup.HOST_LINK) in calls


def test_network_firewall_setup_scopes_traffic_to_private_uplink(config, monkeypatch):
    calls = []
    monkeypatch.setattr(setup, "run", lambda *args, **kwargs: calls.append(args))
    setup.network_up(config)
    assert ("ip", "netns", "add", setup.NAMESPACE) in calls
    rules = [c for c in calls if c[0] == "iptables" and "-A" in c]
    assert len(rules) == 3
    assert all(config["uplink"] in c for c in rules)
    assert all("DOCKER" not in c for c in calls)


@pytest.mark.parametrize("status", [0, 23])
def test_installation_shell_records_output_and_real_exit_status(tmp_path, status):
    logdir = tmp_path / "logs with spaces"
    logdir.mkdir()
    argv = [sys.executable, "-c", f"print('progress'); raise SystemExit({status})"]
    result = subprocess.run(
        ["bash", "-c", setup.installation_shell(argv, logdir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status
    assert (logdir / "exit-status").read_text().strip() == str(status)
    assert (logdir / "console.log").read_text() == "progress\n"
