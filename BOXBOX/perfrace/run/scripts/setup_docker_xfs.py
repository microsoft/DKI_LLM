#!/usr/bin/env python3
"""Provision a separate, quota-capable Docker on a Debian/Ubuntu systemd host."""

import argparse
import grp
import http.server
import ipaddress
import json
import os
import pwd
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

CONFIG = Path("/etc/perfrace-docker")
HELPER = Path("/usr/local/libexec/perfrace-docker.py")
SYSTEMD_UNITS = Path("/etc/systemd/system")
NETNS_CONFIG = Path("/etc/netns")
SERVICE = "perfrace-docker.service"
NETWORK_SERVICE = "perfrace-docker-network.service"
NAMESPACE = "perfrace-docker"
HOST_LINK = "pfr-host"
PEER_LINK = "pfr-peer"
FORWARD_CHAIN = "PFR_DOCKER_FWD"
NAT_CHAIN = "PFR_DOCKER_NAT"
SOCKET = "unix:///run/perfrace-docker/docker.sock"
IMAGE = "busybox:1.37.0"
GIB = 1024**3


def run(*args, capture=False, check=True, **kwargs):
    print("+", shlex.join(map(str, args)), flush=True)
    return subprocess.run(
        list(map(str, args)), text=True, capture_output=capture, check=check, **kwargs
    )


def docker(*args, **kwargs):
    return run("docker", "--host", SOCKET, *args, **kwargs)


def settings():
    return json.loads((CONFIG / "setup.json").read_text())


def write(path, text, mode=0o644):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write(text)
    path.chmod(mode)


def topology(config):
    uplink = ipaddress.IPv4Network(config["uplink"])
    pool = ipaddress.IPv4Network(config["pool"])
    if uplink.prefixlen != 30 or pool.prefixlen != 16 or uplink.overlaps(pool):
        raise ValueError("Use a disjoint /30 uplink and /16 container pool.")
    return str(uplink[1]), str(uplink[2]), str(pool[1])


def daemon_config(config):
    host, _, bridge = topology(config)
    pool = ipaddress.IPv4Network(config["pool"])
    # A private network namespace isolates Docker's bridges and firewall tables.
    return {
        "data-root": str(Path(config["storage_dir"]) / "mnt/docker"),
        "exec-root": "/run/perfrace-docker/exec",
        "pidfile": "/run/perfrace-docker/dockerd.pid",
        "hosts": [SOCKET],
        "group": "docker",
        "storage-driver": "overlay2",
        "features": {"containerd-snapshotter": False},
        "bip": bridge + "/24",
        "default-address-pools": [
            {"base": str(list(pool.subnets(prefixlen_diff=1))[1]), "size": 24}
        ],
        "host-gateway-ips": [host],
        "containerd-namespace": "perfrace",
        "containerd-plugins-namespace": "perfrace-plugins",
    }


def preflight(config):
    topology(config)
    user = pwd.getpwnam(config["user"])
    docker_group = grp.getgrnam("docker")
    if user.pw_uid != 0 and (
        user.pw_gid != docker_group.gr_gid and config["user"] not in docker_group.gr_mem
    ):
        raise ValueError("The selected user must already belong to the docker group.")
    storage = Path(config["storage_dir"])
    if not storage.is_absolute() or storage.resolve() != storage:
        raise ValueError("storage-dir must be an absolute, symlink-free path.")
    if any(
        c not in "/-_.abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        for c in str(storage)
    ):
        raise ValueError("Use a storage path containing only letters, numbers, /, -, _, and .")
    if not storage.parent.is_dir() or storage.parent.stat().st_uid != 0:
        raise ValueError("The storage parent must exist and be owned by root.")
    reserved = [
        storage,
        CONFIG,
        HELPER,
        NETNS_CONFIG / NAMESPACE,
        Path("/run/netns") / NAMESPACE,
        Path("/sys/class/net") / HOST_LINK,
        SYSTEMD_UNITS / SERVICE,
        SYSTEMD_UNITS / NETWORK_SERVICE,
    ]
    for path in reserved:
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to replace existing path: {path}")
    if config["size_gib"] < 32:
        raise ValueError("Use at least 32 GiB.")
    if shutil.disk_usage(storage.parent).free < (config["size_gib"] + 8) * GIB:
        raise ValueError("Insufficient backing space: require image capacity plus 8 GiB free.")
    for tool in (
        "docker",
        "dockerd",
        "ip",
        "iptables",
        "systemctl",
        "systemd-escape",
        "python3",
        "findmnt",
        "modprobe",
        "runuser",
    ):
        if shutil.which(tool) is None:
            raise ValueError(f"Install prerequisite: {tool}")
    if not Path("/run/systemd/system").is_dir():
        raise ValueError("A running systemd host is required.")
    if not Path("/sys/fs/cgroup/cgroup.controllers").is_file():
        raise ValueError("A host using cgroup v2 is required.")
    if Path("/proc/sys/net/ipv4/ip_forward").read_text().strip() != "1":
        raise ValueError("Host IPv4 forwarding must already be enabled for Docker.")
    if os.geteuid() == 0:
        for table, chain in (("filter", FORWARD_CHAIN), ("nat", NAT_CHAIN)):
            if (
                run(
                    "iptables", "-w", "-t", table, "-S", chain, check=False, capture=True
                ).returncode
                == 0
            ):
                raise ValueError(f"Refusing to replace existing firewall chain {chain}")
    routes = json.loads(
        run("ip", "-j", "-4", "route", "show", "table", "all", capture=True).stdout
    )
    for route in routes:
        dst = route.get("dst", "default")
        if dst == "default":
            continue
        network = ipaddress.IPv4Network(dst, strict=False)
        for chosen in (config["uplink"], config["pool"]):
            if network.overlaps(ipaddress.IPv4Network(chosen)):
                raise ValueError(f"{chosen} overlaps host route {dst}; choose another range.")
    # Use real DNS servers, not a host-local systemd-resolved stub.
    for path in (Path("/run/systemd/resolve/resolv.conf"), Path("/etc/resolv.conf")):
        if path.exists():
            servers = [
                line.split()[1]
                for line in path.read_text().splitlines()
                if line.startswith("nameserver ") and len(line.split()) >= 2
            ]
            servers = [
                s
                for s in servers
                if isinstance(ipaddress.ip_address(s), ipaddress.IPv4Address)
                and not ipaddress.ip_address(s).is_loopback
            ]
            if servers:
                return servers
    raise ValueError("No routable IPv4 DNS server found; configure host DNS first.")


def network_up(config):
    host, peer, _ = topology(config)
    # Refuse existing namespaces, links, and chains instead of adopting them.
    run("ip", "netns", "add", NAMESPACE)
    run("ip", "link", "add", HOST_LINK, "type", "veth", "peer", "name", PEER_LINK)
    run("ip", "link", "set", PEER_LINK, "netns", NAMESPACE)
    run("ip", "addr", "add", host + "/30", "dev", HOST_LINK)
    run("ip", "link", "set", HOST_LINK, "up")
    run("ip", "-n", NAMESPACE, "addr", "add", peer + "/30", "dev", PEER_LINK)
    run("ip", "-n", NAMESPACE, "link", "set", PEER_LINK, "up")
    run("ip", "-n", NAMESPACE, "link", "set", "lo", "up")
    run("ip", "-n", NAMESPACE, "route", "add", "default", "via", host)
    run("ip", "netns", "exec", NAMESPACE, "sysctl", "-w", "net.ipv4.ip_forward=1")
    run("iptables", "-w", "-N", FORWARD_CHAIN)
    run(
        "iptables",
        "-w",
        "-A",
        FORWARD_CHAIN,
        "-i",
        HOST_LINK,
        "-s",
        config["uplink"],
        "-j",
        "ACCEPT",
    )
    run(
        "iptables",
        "-w",
        "-A",
        FORWARD_CHAIN,
        "-o",
        HOST_LINK,
        "-d",
        config["uplink"],
        "-m",
        "conntrack",
        "--ctstate",
        "ESTABLISHED,RELATED",
        "-j",
        "ACCEPT",
    )
    run("iptables", "-w", "-I", "FORWARD", "1", "-j", FORWARD_CHAIN)
    run("iptables", "-w", "-t", "nat", "-N", NAT_CHAIN)
    run(
        "iptables",
        "-w",
        "-t",
        "nat",
        "-A",
        NAT_CHAIN,
        "-s",
        config["uplink"],
        "!",
        "-o",
        HOST_LINK,
        "-j",
        "MASQUERADE",
    )
    run("iptables", "-w", "-t", "nat", "-I", "POSTROUTING", "1", "-j", NAT_CHAIN)


def network_down():
    # Remove only this installer's named rules; never flush shared firewall tables.
    for table, parent, chain in (
        ("filter", "FORWARD", FORWARD_CHAIN),
        ("nat", "POSTROUTING", NAT_CHAIN),
    ):
        run("iptables", "-w", "-t", table, "-D", parent, "-j", chain, check=False)
        run("iptables", "-w", "-t", table, "-F", chain, check=False)
        run("iptables", "-w", "-t", table, "-X", chain, check=False)
    run("ip", "link", "del", HOST_LINK, check=False)
    run("ip", "netns", "del", NAMESPACE, check=False)


def unit_files(config, mount_unit):
    mount = Path(config["storage_dir"]) / "mnt"
    python = shutil.which("python3")
    dockerd = shutil.which("dockerd")
    return {
        mount_unit: f"""[Unit]
Description=PerfRace XFS quota storage
RequiresMountsFor={config["storage_dir"]}

[Mount]
What={config["storage_dir"]}/docker.xfs
Where={mount}
Type=xfs
Options=loop,pquota
""",
        NETWORK_SERVICE: f"""[Unit]
Description=PerfRace Docker network namespace
After=network-online.target
Wants=network-online.target
PartOf={SERVICE}

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={python} {HELPER} --network-up
ExecStopPost={python} {HELPER} --network-down
""",
        SERVICE: f"""[Unit]
Description=PerfRace quota-capable Docker
Requires={mount_unit} {NETWORK_SERVICE}
After={mount_unit} {NETWORK_SERVICE}
BindsTo={mount_unit} {NETWORK_SERVICE}

[Service]
Type=notify
RuntimeDirectory=perfrace-docker
RuntimeDirectoryMode=0755
# systemd preserves /sys submounts (including cgroups) when entering the netns.
NetworkNamespacePath=/run/netns/{NAMESPACE}
BindReadOnlyPaths={NETNS_CONFIG}/{NAMESPACE}/resolv.conf:/etc/resolv.conf
# Hide the host socket; managed containerd needs writable space for shim sockets.
TemporaryFileSystem=/run/containerd:rw
ExecStartPre=/usr/bin/findmnt -rn -M {mount} -t xfs -O prjquota
ExecStartPre=/usr/bin/findmnt -rn -M /sys/fs/cgroup -t cgroup2
ExecStartPre=/usr/bin/findmnt -rn -M /run/containerd -t tmpfs -O rw
ExecStart={dockerd} --config-file={CONFIG}/daemon.json
Delegate=yes
KillMode=control-group
TimeoutStartSec=120
TimeoutStopSec=120
LimitNOFILE=infinity
LimitNPROC=infinity
TasksMax=infinity

[Install]
WantedBy=multi-user.target
""",
    }


def verify(config):
    info = json.loads(docker("info", "--format", "{{json .}}", capture=True).stdout)
    if info["DockerRootDir"] != daemon_config(config)["data-root"]:
        raise ValueError("Wrong Docker data-root")
    if info["Driver"] != "overlay2":
        raise ValueError("Expected classic overlay2 storage")
    if dict(info["DriverStatus"]).get("Backing Filesystem") != "xfs":
        raise ValueError("Expected XFS")
    docker("pull", IMAGE)
    probe = (
        "set -eu; dd if=/dev/zero of=/quota-probe bs=1M count=1 2>/dev/null; rm /quota-probe; "
        "rc=0; out=$(dd if=/dev/zero of=/quota-probe bs=1M count=64 2>&1) || rc=$?; "
        'test "$rc" -ne 0; echo "$out" | grep -q "No space left on device"; rm /quota-probe; '
        "dd if=/dev/zero of=/quota-probe bs=1M count=1 2>/dev/null; echo QUOTA_ENFORCED"
    )
    docker(
        "run", "--rm", "--network", "none", "--storage-opt", "size=32M", IMAGE, "sh", "-c", probe
    )
    nonce = uuid.uuid4().hex

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/" + nonce else 404)
            self.end_headers()
            if self.path == "/" + nonce:
                self.wfile.write(nonce.encode())

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("0.0.0.0", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    network = "perfrace-setup-" + nonce[:12]
    created = False
    try:
        docker("network", "create", network)
        created = True
        result = docker(
            "run",
            "--rm",
            "--network",
            network,
            "--add-host",
            "host.docker.internal:host-gateway",
            IMAGE,
            "wget",
            "-q",
            "-T",
            "15",
            "-O",
            "-",
            f"http://host.docker.internal:{server.server_port}/{nonce}",
            capture=True,
        )
        if result.stdout != nonce:
            raise ValueError("Container cannot reach host-side proxy listener")
        docker(
            "run",
            "--rm",
            "--network",
            network,
            IMAGE,
            "sh",
            "-ec",
            "nslookup example.com >/dev/null; wget -q -T 30 -O /dev/null http://example.com",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        if created:
            docker("network", "rm", network)
    user = pwd.getpwnam(config["user"])
    context_cmd = [
        "runuser",
        "-u",
        config["user"],
        "--",
        "env",
        f"HOME={user.pw_dir}",
        f"DOCKER_CONFIG={user.pw_dir}/.docker",
        "docker",
    ]
    existing = run(*context_cmd, "context", "inspect", "perfrace", capture=True, check=False)
    if existing.returncode == 0:
        if json.loads(existing.stdout)[0]["Endpoints"]["docker"]["Host"] != SOCKET:
            raise ValueError("Existing perfrace context points elsewhere; refusing to replace it")
    else:
        run(*context_cmd, "context", "create", "perfrace", "--docker", f"host={SOCKET}")
    print("PASS: XFS quota exhaustion/recovery, host access, DNS and container egress.")
    print("Ready: DOCKER_CONTEXT=perfrace docker info")
    print("The user's default context and the existing Docker daemon were not changed.")


def install(config):
    state_path = CONFIG / "setup.json"
    if state_path.exists():
        saved = settings()
        for key, value in config.items():
            if saved.get(key) != value:
                raise ValueError(f"Existing installation differs at {key}; refusing to overwrite.")
        if saved.get("installed") is not True:
            raise ValueError(
                "An incomplete install exists. Inspect its logs; no files were overwritten."
            )
        verify(saved)
        return
    dns = preflight(config)
    if not shutil.which("mkfs.xfs"):
        run("apt-get", "update")
        run("apt-get", "install", "-y", "--no-install-recommends", "xfsprogs")
    run("modprobe", "xfs")
    mount = Path(config["storage_dir"]) / "mnt"
    mount_unit = run(
        "systemd-escape", "--path", "--suffix=mount", mount, capture=True
    ).stdout.strip()
    units = unit_files(config, mount_unit)
    for name in units:
        if (SYSTEMD_UNITS / name).exists():
            raise ValueError(f"Refusing to overwrite existing unit {name}")
    # Validate daemon options before creating or formatting any filesystem.
    CONFIG.mkdir(mode=0o755)
    write(CONFIG / "setup.json", json.dumps(config, indent=2) + "\n", 0o600)
    write(CONFIG / "daemon.json", json.dumps(daemon_config(config), indent=2) + "\n")
    run("dockerd", "--validate", "--config-file", CONFIG / "daemon.json")
    write(HELPER, Path(__file__).read_text(), 0o755)
    write(
        NETNS_CONFIG / NAMESPACE / "resolv.conf",
        "".join(f"nameserver {server}\n" for server in dns),
    )
    mount.parent.mkdir(mode=0o711)
    mount.mkdir(mode=0o711)
    image = mount.parent / "docker.xfs"
    with image.open("xb") as handle:
        image.chmod(0o600)
        handle.truncate(config["size_gib"] * GIB)
    run("mkfs.xfs", "-q", "-n", "ftype=1", image)
    for name, text in units.items():
        write(SYSTEMD_UNITS / name, text)
    run("systemctl", "daemon-reload")
    run("systemctl", "enable", "--now", SERVICE)
    config["installed"] = True
    state_path.write_text(json.dumps(config, indent=2) + "\n")
    verify(config)


def repair_service():
    """Replace only an inactive installer's Docker unit; preserve disk and network."""
    config = settings()
    service = SYSTEMD_UNITS / SERVICE
    if service.is_symlink() or not service.is_file():
        raise ValueError("Expected a regular installer-owned service file.")
    current = service.read_text()
    mount = Path(config["storage_dir"]) / "mnt"
    if (
        "Description=PerfRace quota-capable Docker\n" not in current
        or f"--config-file={CONFIG}/daemon.json\n" not in current
        or f"-M {mount} -t xfs -O prjquota\n" not in current
        or json.loads((CONFIG / "daemon.json").read_text()) != daemon_config(config)
    ):
        raise ValueError("Service/configuration was customized; refusing automatic replacement.")
    state = run(
        "systemctl", "show", SERVICE, "--property=ActiveState", "--value", capture=True
    ).stdout.strip()
    if state not in {"inactive", "failed"}:
        raise ValueError(f"Service is {state}; finish its runs and stop it before repair.")
    # Check the existing quota mount; recovery never creates or formats an image.
    run("findmnt", "-rn", "-M", mount, "-t", "xfs", "-O", "prjquota")
    mount_unit = run(
        "systemd-escape", "--path", "--suffix=mount", mount, capture=True
    ).stdout.strip()
    backup = CONFIG / ("service-backup-" + uuid.uuid4().hex + ".txt")
    write(backup, current, 0o600)
    replacement = service.with_name(service.name + "." + uuid.uuid4().hex + ".tmp")
    write(replacement, unit_files(config, mount_unit)[SERVICE])
    replacement.replace(service)
    print(f"Previous service saved to {backup}")
    run("systemctl", "daemon-reload")
    run("systemctl", "start", SERVICE)
    config["installed"] = True
    (CONFIG / "setup.json").write_text(json.dumps(config, indent=2) + "\n")
    verify(config)


def installation_shell(argv, logdir):
    record = 'printf "%s\\n" "$?" > ' + shlex.quote(str(logdir / "exit-status"))
    return (
        "set -o pipefail; trap "
        + shlex.quote(record)
        + " EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; "
        + shlex.join(argv)
        + " 2>&1 | tee "
        + shlex.quote(str(logdir / "console.log"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-dir", default="/var/lib/perfrace-xfs")
    parser.add_argument("--size-gib", type=int, default=256)
    parser.add_argument(
        "--user", default=os.environ.get("SUDO_USER") or pwd.getpwuid(os.getuid()).pw_name
    )
    parser.add_argument("--uplink", default="192.168.239.0/30")
    parser.add_argument("--pool", default="172.30.0.0/16")
    parser.add_argument("--check", action="store_true", help="Read-only prerequisite check")
    parser.add_argument(
        "--repair-service",
        action="store_true",
        help="Update an inactive PerfRace Docker service and recheck its existing storage",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--network-up", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--network-down", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        os.environ.pop(name, None)
    os.environ["DEBIAN_FRONTEND"] = "noninteractive"
    os.environ["NEEDRESTART_MODE"] = "l"
    config = {
        name: getattr(args, name) for name in ("storage_dir", "size_gib", "user", "uplink", "pool")
    }
    if args.check:
        preflight(config)
        print(
            "PASS: read-only preflight. Root installation and live quota verification still required."
        )
        return
    if os.geteuid() != 0:
        parser.error("Run with sudo, or use --check for a read-only preflight.")
    if args.network_up:
        network_up(settings())
    elif args.network_down:
        network_down()
    elif args.worker:
        if not os.environ.get("TMUX"):
            raise ValueError("Installation worker must run in tmux.")
        if args.repair_service:
            repair_service()
        else:
            install(config)
    else:
        if args.repair_service:
            settings()  # Require an existing installation before starting a worker.
        elif not (CONFIG / "setup.json").exists():
            preflight(config)
        if not shutil.which("tmux"):
            run("apt-get", "update")
            run("apt-get", "install", "-y", "--no-install-recommends", "tmux")
        tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
        logdir = Path("/var/log/perfrace-docker") / tag
        logdir.mkdir(parents=True, mode=0o700)
        copy = logdir / "setup.py"
        write(copy, Path(__file__).read_text(), 0o700)
        argv = [sys.executable, "-u", str(copy), "--worker"]
        if args.repair_service:
            argv.append("--repair-service")
        for name, value in config.items():
            argv.extend(["--" + name.replace("_", "-"), str(value)])
        shell = installation_shell(argv, logdir)
        run(
            "tmux",
            "-L",
            "perfrace-admin",
            "new-session",
            "-d",
            "-s",
            "setup-" + tag,
            "bash",
            "-c",
            shell,
        )
        print(f"Logs: {logdir}")
        print(f"Attach: sudo tmux -L perfrace-admin attach -t setup-{tag}")
        print("Detach: Ctrl-b d")
        print(f"Completion: sudo cat {logdir}/exit-status  (0 means all checks passed)")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, AssertionError, subprocess.CalledProcessError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
