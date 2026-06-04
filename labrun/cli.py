from __future__ import annotations

import argparse
import datetime as dt
import os
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CONFIG_NAMES = ("labrun.toml", ".labrun.toml")
DEFAULT_SERVERS_NAME = "servers.toml"
DEFAULT_EXCLUDES = (
    ".git/",
    ".venv/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "node_modules/",
    "wandb/",
    "runs/",
    "outputs/",
    "checkpoints/",
    "*.pyc",
)


@dataclass(frozen=True)
class Server:
    name: str
    ssh: str
    port: int | None
    ssh_options: tuple[str, ...]
    password: str | None


@dataclass(frozen=True)
class SlurmConfig:
    partition: str
    gpus: int
    time: str
    extra_args: tuple[str, ...]


@dataclass(frozen=True)
class Host:
    name: str
    server: Server
    remote_root: str
    env: tuple[str, ...]
    setup: tuple[str, ...]
    excludes: tuple[str, ...]
    result_paths: tuple[str, ...]
    shell: str
    scheduler: str
    slurm: SlurmConfig


@dataclass(frozen=True)
class Config:
    path: Path
    project: Path
    servers: dict[str, Server]
    hosts: dict[str, Host]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, args.project)
        return args.func(config, args)
    except LabrunError as exc:
        print(f"labrun: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"labrun: command failed with exit code {exc.returncode}", file=sys.stderr)
        print("+ " + " ".join(shlex.quote(str(arg)) for arg in exc.cmd), file=sys.stderr)
        return exc.returncode
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="labrun",
        description="Sync local code to SSH hosts and run experiments remotely.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        help="Path to labrun.toml. Defaults to labrun.toml or .labrun.toml in the project.",
    )
    parser.add_argument(
        "-p",
        "--project",
        type=Path,
        default=Path.cwd(),
        help="Local project directory to sync. Defaults to the current directory.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    hosts = sub.add_parser("hosts", help="List configured hosts.")
    hosts.set_defaults(func=cmd_hosts)

    ls_server = sub.add_parser("ls_server", help="Check which configured servers are reachable.")
    ls_server.add_argument("--timeout", type=int, default=5, help="SSH connect timeout in seconds.")
    ls_server.set_defaults(func=cmd_ls_server)

    gpu = sub.add_parser("gpu", help="Run nvidia-smi on a configured server.")
    gpu.add_argument("server", help="Server name from servers.toml.")
    gpu.set_defaults(func=cmd_gpu)

    sync = sub.add_parser("sync", help="Rsync local code to a host.")
    sync.add_argument("host")
    sync.add_argument("--delete", action="store_true", help="Delete remote files missing locally.")
    sync.set_defaults(func=cmd_sync)

    fetch = sub.add_parser("fetch", help="Rsync remote code from a host to the local project.")
    fetch.add_argument("host")
    fetch.add_argument("--delete", action="store_true", help="Delete local files missing remotely.")
    fetch.add_argument("--dry-run", action="store_true", help="Show what would be copied.")
    fetch.set_defaults(func=cmd_fetch)

    setup = sub.add_parser("setup", help="Run setup commands on a host.")
    setup.add_argument("host")
    setup.set_defaults(func=cmd_setup)

    run = sub.add_parser("run", help="Sync code and run a command remotely.")
    run.add_argument("host")
    run.add_argument("command", nargs=argparse.REMAINDER, help="Command to run remotely.")
    run.add_argument("--name", help="Run name. Defaults to a timestamp.")
    run.add_argument("--no-sync", action="store_true", help="Skip rsync before running.")
    run.add_argument("--partition", help="Slurm partition for scheduler='slurm' hosts.")
    run.add_argument("--gpus", type=int, help="GPU count for scheduler='slurm' hosts.")
    run.add_argument("--time", help="Slurm time limit, for example 02:00:00.")
    run.add_argument(
        "--slurm-arg",
        action="append",
        default=(),
        help="Extra argument passed to gpu-sbatch. Can be used multiple times.",
    )
    run.set_defaults(func=cmd_run)

    exec_cmd = sub.add_parser("exec", help="Sync code and run a command in the foreground.")
    exec_cmd.add_argument("host")
    exec_cmd.add_argument("command", nargs=argparse.REMAINDER, help="Command to run remotely.")
    exec_cmd.add_argument("--no-sync", action="store_true", help="Skip rsync before running.")
    exec_cmd.set_defaults(func=cmd_exec)

    logs = sub.add_parser("logs", help="Follow or print a remote run log.")
    logs.add_argument("host")
    logs.add_argument("run_name")
    logs.add_argument("--no-follow", action="store_true", help="Print current log and exit.")
    logs.set_defaults(func=cmd_logs)

    status = sub.add_parser("status", help="Show remote tmux sessions for a host.")
    status.add_argument("host")
    status.set_defaults(func=cmd_status)

    pull = sub.add_parser("pull", help="Pull result paths from the host.")
    pull.add_argument("host")
    pull.add_argument("--dest", type=Path, default=Path("remote_results"))
    pull.set_defaults(func=cmd_pull)

    shell = sub.add_parser("shell", help="Open an interactive shell in the remote project directory.")
    shell.add_argument("host")
    shell.set_defaults(func=cmd_shell)

    return parser


def cmd_hosts(config: Config, _args: argparse.Namespace) -> int:
    for host in config.hosts.values():
        print(f"{host.name}\t{host.server.name}\t{host.scheduler}\t{host.server.ssh}\t{host.remote_root}")
    return 0


def cmd_ls_server(config: Config, args: argparse.Namespace) -> int:
    if not config.servers:
        raise LabrunError("no servers configured")
    print("name\tssh\tstatus")
    for server in config.servers.values():
        status = probe_server(server, timeout=args.timeout)
        if status != "unreachable":
            print(f"{server.name}\t{server.ssh}\t{status}")
    return 0


def cmd_gpu(config: Config, args: argparse.Namespace) -> int:
    server = get_server(config, args.server)
    ssh_server(server, "nvidia-smi", check=True, interactive=True)
    return 0


def cmd_sync(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    sync_project(config, host, delete=args.delete)
    return 0


def cmd_fetch(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    fetch_project(config, host, delete=args.delete, dry_run=args.dry_run)
    return 0


def cmd_setup(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    sync_project(config, host, delete=False)
    if not host.setup:
        print(f"No setup commands configured for {host.name}.")
        return 0
    script = " && ".join(f"({cmd})" for cmd in host.setup)
    ssh(host, remote_cd(host, with_host_env(host, script)), check=True)
    return 0


def cmd_run(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    command = " ".join(args.command).strip()
    if not command:
        raise LabrunError("run requires a command, for example: labrun run gpu1 python train.py")

    if not args.no_sync:
        sync_project(config, host, delete=False)

    run_name = args.name or dt.datetime.now().strftime("run-%Y%m%d-%H%M%S")
    if host.scheduler == "slurm":
        return run_slurm(host, run_name, command, args)
    if host.scheduler != "tmux":
        raise LabrunError(f"hosts.{host.name}.scheduler must be 'tmux' or 'slurm'")

    session = tmux_session(run_name)
    log_path = f"logs/{shell_quote(run_name)}.log"
    logged_command = f"{with_host_env(host, command)} 2>&1 | tee -a {log_path}"
    shell_command = f"{host.shell} -lc {shlex.quote(logged_command)}"
    remote_command = (
        "mkdir -p logs && "
        f"tmux new-session -d -s {shell_quote(session)} "
        f"{shell_quote(shell_command)}"
    )
    ssh(host, remote_cd(host, remote_command), check=True)
    print(f"Started {run_name} on {host.name}.")
    print(f"Session: {session}")
    print(f"Log: {host.remote_root}/logs/{run_name}.log")
    return 0


def cmd_exec(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    command = " ".join(args.command).strip()
    if not command:
        raise LabrunError("exec requires a command, for example: labrun exec gpu1 python hello.py")

    if not args.no_sync:
        sync_project(config, host, delete=False)

    ssh(host, remote_cd(host, with_host_env(host, command)), check=True, interactive=True)
    return 0


def cmd_logs(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    flag = "-n +1" if args.no_follow else "-n +1 -f"
    log = f"logs/{shell_quote(args.run_name)}.log"
    ssh(host, remote_cd(host, f"mkdir -p logs && touch {log} && tail {flag} {log}"), check=True, interactive=True)
    return 0


def cmd_status(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    if host.scheduler == "slurm":
        ssh(host, 'squeue -u "$USER" -o "%.18i %.9P %.30j %.8u %.2t %.10M %.10l %.40R" || true', check=True)
    else:
        ssh(host, "tmux list-sessions || true", check=True)
    return 0


def cmd_pull(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    dest = (config.project / args.dest / host.name).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for remote_path in host.result_paths:
        source = f"{host.server.ssh}:{host.remote_root.rstrip('/')}/{remote_path.rstrip('/')}/"
        target = dest / remote_path
        target.mkdir(parents=True, exist_ok=True)
        cmd = ["rsync", "-az", "--info=progress2"]
        if host.server.port is not None or host.server.ssh_options:
            cmd.extend(["-e", " ".join(["ssh", *ssh_option_args(host.server)])])
        cmd.extend([source, str(target)])
        run(cmd, check=True)
    print(f"Pulled results to {dest}")
    return 0


def cmd_shell(config: Config, args: argparse.Namespace) -> int:
    host = get_host(config, args.host)
    ssh(host, remote_cd(host, with_host_env(host, f"exec {host.shell}")), check=True, interactive=True)
    return 0


def run_slurm(host: Host, run_name: str, command: str, args: argparse.Namespace) -> int:
    partition = args.partition or host.slurm.partition
    gpus = args.gpus if args.gpus is not None else host.slurm.gpus
    time_limit = args.time or host.slurm.time
    if gpus < 1:
        raise LabrunError("--gpus must be >= 1")

    script_path = f"logs/{run_name}.sbatch.sh"
    log_path = f"logs/{run_name}.log"
    script = slurm_batch_script(host, command)
    sbatch_args = [
        "gpu-sbatch",
        "-p",
        partition,
        f"--gres=gpu:{gpus}",
        f"--time={time_limit}",
        f"--job-name={slurm_job_name(run_name)}",
        f"--output={log_path}",
        *host.slurm.extra_args,
        *tuple(args.slurm_arg),
        script_path,
    ]
    remote_command = (
        "mkdir -p logs && "
        f"cat > {shell_quote(script_path)} <<'LABRUN_SLURM_SCRIPT'\n"
        f"{script}\n"
        "LABRUN_SLURM_SCRIPT\n"
        f"chmod +x {shell_quote(script_path)} && "
        + " ".join(shell_quote(arg) for arg in sbatch_args)
    )
    ssh(host, remote_cd(host, remote_command), check=True, interactive=True)
    print(f"Submitted {run_name} on {host.name} with Slurm.")
    print(f"Partition: {partition}")
    print(f"GPUs: {gpus}")
    print(f"Time: {time_limit}")
    print(f"Script: {host.remote_root}/logs/{run_name}.sbatch.sh")
    print(f"Log: {host.remote_root}/logs/{run_name}.log")
    return 0


def slurm_batch_script(host: Host, command: str) -> str:
    lines = [
        "#!/bin/bash",
        "set -e",
        'echo "JOB_ID=${SLURM_JOB_ID:-}"',
        'echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"',
        "nvidia-smi || true",
    ]
    lines.extend(host.env)
    lines.append(command)
    return "\n".join(lines)


def load_config(config_path: Path | None, project_arg: Path) -> Config:
    project = project_arg.expanduser().resolve()
    path = resolve_config_path(config_path, project)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    project = Path(data.get("project", {}).get("root", str(project))).expanduser().resolve()

    servers = load_servers(data, path)
    hosts: dict[str, Host] = {}
    hosts_data = data.get("hosts", {})
    if hosts_data is None:
        hosts_data = {}
    if not isinstance(hosts_data, dict):
        raise LabrunError(f"{path} [hosts] must be a table")

    global_excludes = tuple(data.get("sync", {}).get("exclude", DEFAULT_EXCLUDES))
    global_results = tuple(data.get("results", {}).get("paths", ("logs", "outputs", "runs")))
    for name, item in hosts_data.items():
        try:
            remote_root = str(item["remote_root"])
        except KeyError as exc:
            raise LabrunError(f"hosts.{name} is missing {exc.args[0]!r}") from exc
        server = resolve_host_server(name, item, servers)
        host_excludes = tuple(item.get("exclude", ()))
        hosts[name] = Host(
            name=name,
            server=server,
            remote_root=remote_root,
            env=tuple(item.get("env", ())),
            setup=tuple(item.get("setup", ())),
            excludes=global_excludes + host_excludes,
            result_paths=tuple(item.get("result_paths", global_results)),
            shell=str(item.get("shell", "bash")),
            scheduler=str(item.get("scheduler", "tmux")),
            slurm=parse_slurm_config(name, item),
        )
    return Config(path=path, project=project, servers=servers, hosts=hosts)


def parse_slurm_config(host_name: str, item: dict) -> SlurmConfig:
    raw = item.get("slurm", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise LabrunError(f"hosts.{host_name}.slurm must be a table")
    gpus = int(raw.get("gpus", 1))
    if gpus < 1:
        raise LabrunError(f"hosts.{host_name}.slurm.gpus must be >= 1")
    return SlurmConfig(
        partition=str(raw.get("partition", "normal")),
        gpus=gpus,
        time=str(raw.get("time", "02:00:00")),
        extra_args=tuple(str(arg) for arg in raw.get("extra_args", ())),
    )


def load_servers(data: dict, config_path: Path) -> dict[str, Server]:
    servers: dict[str, Server] = {}
    inline_servers = data.get("servers", {})
    if inline_servers is None:
        inline_servers = {}
    if not isinstance(inline_servers, dict):
        raise LabrunError(f"{config_path} [servers] must be a table")

    servers_path = config_path.parent / DEFAULT_SERVERS_NAME
    if servers_path.exists() and servers_path != config_path:
        servers_data = tomllib.loads(servers_path.read_text(encoding="utf-8"))
        file_servers = servers_data.get("servers", {})
        if not isinstance(file_servers, dict):
            raise LabrunError(f"{servers_path} [servers] must be a table")
        servers.update(parse_servers(file_servers, servers_path))

    servers.update(parse_servers(inline_servers, config_path))
    return servers


def parse_servers(servers_data: dict, source: Path) -> dict[str, Server]:
    servers: dict[str, Server] = {}
    for name, item in servers_data.items():
        try:
            ssh_target = str(item["ssh"])
        except KeyError as exc:
            raise LabrunError(f"{source}: servers.{name} is missing {exc.args[0]!r}") from exc
        servers[name] = Server(
            name=name,
            ssh=ssh_target,
            port=int(item["port"]) if "port" in item else None,
            ssh_options=tuple(str(option) for option in item.get("ssh_options", ())),
            password=str(item["password"]) if "password" in item else None,
        )
    return servers


def resolve_host_server(name: str, item: dict, servers: dict[str, Server]) -> Server:
    if "server" in item:
        server_name = str(item["server"])
        try:
            return servers[server_name]
        except KeyError as exc:
            available = ", ".join(sorted(servers))
            raise LabrunError(
                f"hosts.{name} references unknown server {server_name!r}. Available: {available}"
            ) from exc
    if "ssh" in item:
        return Server(
            name=name,
            ssh=str(item["ssh"]),
            port=int(item["port"]) if "port" in item else None,
            ssh_options=tuple(str(option) for option in item.get("ssh_options", ())),
            password=str(item["password"]) if "password" in item else None,
        )
    raise LabrunError(f"hosts.{name} must set either 'server' or 'ssh'")


def resolve_config_path(config_path: Path | None, project: Path) -> Path:
    if config_path:
        path = config_path.expanduser().resolve()
        if not path.exists():
            raise LabrunError(f"config file not found: {path}")
        return path
    for name in DEFAULT_CONFIG_NAMES:
        candidate = project / name
        if candidate.exists():
            return candidate
    raise LabrunError(
        f"no config found in {project}; create labrun.toml or pass --config"
    )


def get_host(config: Config, name: str) -> Host:
    try:
        return config.hosts[name]
    except KeyError as exc:
        available = ", ".join(sorted(config.hosts))
        raise LabrunError(f"unknown host {name!r}. Available: {available}") from exc


def get_server(config: Config, name: str) -> Server:
    try:
        return config.servers[name]
    except KeyError as exc:
        available = ", ".join(sorted(config.servers))
        raise LabrunError(f"unknown server {name!r}. Available: {available}") from exc


def sync_project(config: Config, host: Host, delete: bool) -> None:
    ssh(host, f"mkdir -p {shell_quote(host.remote_root)}", check=True)
    cmd = ["rsync", "-az", "--info=progress2"]
    env = password_env(host.server)
    if host.server.password:
        cmd = ["sshpass", "-e", *cmd]
    if host.server.port is not None or host.server.ssh_options:
        cmd.extend(["-e", " ".join(["ssh", *ssh_option_args(host.server)])])
    if delete:
        cmd.append("--delete")
    for pattern in host.excludes:
        cmd.extend(["--exclude", pattern])
    cmd.extend([ensure_trailing_slash(config.project), f"{host.server.ssh}:{host.remote_root.rstrip('/')}/"])
    run(cmd, check=True, env=env)


def fetch_project(config: Config, host: Host, delete: bool, dry_run: bool) -> None:
    config.project.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-az", "--info=progress2"]
    env = password_env(host.server)
    if host.server.password:
        cmd = ["sshpass", "-e", *cmd]
    if dry_run:
        cmd.append("--dry-run")
    if host.server.port is not None or host.server.ssh_options:
        cmd.extend(["-e", " ".join(["ssh", *ssh_option_args(host.server)])])
    if delete:
        cmd.append("--delete")
    for pattern in host.excludes:
        cmd.extend(["--exclude", pattern])
    source = f"{host.server.ssh}:{host.remote_root.rstrip('/')}/"
    cmd.extend([source, ensure_trailing_slash(config.project)])
    run(cmd, check=True, env=env)


def remote_cd(host: Host, command: str) -> str:
    return f"cd {shell_quote(host.remote_root)} && {command}"


def with_host_env(host: Host, command: str) -> str:
    if not host.env:
        return command
    prefix = " && ".join(host.env)
    return f"{prefix} && {command}"


def ssh(host: Host, command: str, *, check: bool, interactive: bool = False) -> subprocess.CompletedProcess[str]:
    return ssh_server(host.server, command, check=check, interactive=interactive)


def ssh_server(server: Server, command: str, *, check: bool, interactive: bool = False) -> subprocess.CompletedProcess[str]:
    args = ["ssh"]
    env = password_env(server)
    if server.password:
        args = ["sshpass", "-e", *args]
    args.extend(ssh_option_args(server))
    if interactive:
        args.append("-t")
    args.extend([server.ssh, command])
    return run(args, check=check, env=env)


def ssh_option_args(server: Server) -> list[str]:
    args: list[str] = []
    if server.port is not None:
        args.extend(["-p", str(server.port)])
    args.extend(server.ssh_options)
    return args


def probe_server(server: Server, timeout: int) -> str:
    args = [
        "ssh",
        *ssh_option_args(server),
        "-o",
        f"ConnectTimeout={timeout}",
        server.ssh,
        "true",
    ]
    if not server.password:
        args[1:1] = ["-o", "BatchMode=yes"]
    env = password_env(server)
    if server.password:
        args = ["sshpass", "-e", *args]
    completed = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if completed.returncode == 0:
        return "ok"
    stderr = completed.stderr.lower()
    if "permission denied" in stderr or "publickey" in stderr or "password" in stderr:
        return "auth_required"
    return "unreachable"


def password_env(server: Server) -> dict[str, str] | None:
    if not server.password:
        return None
    return {**os.environ, "SSHPASS": server.password}


def run(args: list[str], *, check: bool, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+ " + " ".join(shlex.quote(arg) for arg in args), file=sys.stderr)
    return subprocess.run(args, check=check, text=True, env=env)


def ensure_trailing_slash(path: Path) -> str:
    value = str(path)
    return value if value.endswith("/") else value + "/"


def shell_quote(value: str) -> str:
    return shlex.quote(value)


def tmux_session(run_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in run_name)
    return f"labrun-{cleaned}"


def slurm_job_name(run_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in run_name)
    return f"labrun-{cleaned}"[:128]


class LabrunError(Exception):
    pass


if __name__ == "__main__":
    raise SystemExit(main())
