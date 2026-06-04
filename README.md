# labrun

`labrun` is a small SSH/rsync experiment runner. It keeps your source code on
your local machine, syncs it to a remote server, runs commands over SSH, launches
long jobs in `tmux` or Slurm, tails logs, and pulls selected result folders back.

## Layout

```text
labrun_public/
├── bin/labrun                 # Direct launcher
├── labrun/                    # Python package
├── deployments/               # Example deployment files
│   ├── README.md
│   ├── servers.example.toml
│   └── labrun.example.toml
├── labrun.example.toml        # Standalone example config
└── pyproject.toml
```

The intended workflow is:

1. Edit code locally.
2. Sync the local project to a remote machine.
3. Run experiments remotely.
4. Pull logs and results back when needed.

## Install Or Run Directly

Run without installing:

```bash
./bin/labrun --help
```

Or install in editable mode:

```bash
python3 -m pip install -e .
labrun --help
```

## Configuration

Create a project config such as `labrun.toml` in your project, or pass a config
with `--config`.

You can define servers inline:

```toml
[servers.gpu_box]
ssh = "user@example.com"
port = 22

[hosts.train]
server = "gpu_box"
remote_root = "/remote/path/to/my-project"
shell = "bash"
```

Or keep shared server definitions in a sibling `servers.toml` file and let your
project config reference them by name:

```text
deployments/
├── servers.toml
└── my-project.toml
```

Do not commit private hostnames, internal IPs, usernames, SSH options, passwords,
or machine-specific local paths to a public repository. Prefer SSH keys over
password-based login.

## Example

Copy the examples and edit the placeholders:

```bash
cp deployments/servers.example.toml deployments/servers.toml
cp deployments/labrun.example.toml deployments/my-project.toml
```

Then run:

```bash
LABRUN=./bin/labrun
CFG=deployments/my-project.toml
PROJECT=/path/to/my-project

$LABRUN -c $CFG -p $PROJECT hosts
$LABRUN -c $CFG -p $PROJECT ls_server
$LABRUN -c $CFG -p $PROJECT sync train
$LABRUN -c $CFG -p $PROJECT setup train
$LABRUN -c $CFG -p $PROJECT exec train python3 hello.py
```

For long-running jobs:

```bash
$LABRUN -c $CFG -p $PROJECT run train --name exp001 python3 train.py
$LABRUN -c $CFG -p $PROJECT logs train exp001
$LABRUN -c $CFG -p $PROJECT status train
$LABRUN -c $CFG -p $PROJECT pull train
```

`run`, `exec`, and `setup` sync before running by default. Add `--no-sync` to
`run` or `exec` when you intentionally want to reuse the remote copy.

### Slurm Hosts

For clusters where GPU programs must be submitted through Slurm, set
`scheduler = "slurm"` on the host. `labrun run` will write
`logs/<run_id>.sbatch.sh` on the remote machine and submit it with `gpu-sbatch`.

```toml
[hosts.slurm_train]
server = "slurm_cluster"
remote_root = "/remote/path/to/my-project"
shell = "bash"
scheduler = "slurm"
env = [
  "source ~/miniconda3/etc/profile.d/conda.sh",
  "conda activate myenv",
]

[hosts.slurm_train.slurm]
partition = "normal"
gpus = 1
time = "02:00:00"
# extra_args = ["--cpus-per-task=8", "--mem=64G"]
```

Submit with the configured defaults:

```bash
$LABRUN -c $CFG -p $PROJECT run slurm_train --name exp001 python3 train.py
```

Override Slurm resources for one run:

```bash
$LABRUN -c $CFG -p $PROJECT run slurm_train --name exp002 --partition short --gpus 2 --time 04:00:00 torchrun --nproc_per_node=2 train.py
```

For Slurm hosts, `status` shows `squeue -u "$USER"` and `logs` follows
`logs/<run_id>.log`.

## Commands

- `hosts`: list configured hosts.
- `ls_server`: check which configured servers are reachable.
- `gpu <server>`: run `nvidia-smi` on a configured server.
- `sync <host>`: sync local project files to the remote project directory.
- `fetch <host>`: sync remote project files back to the local project directory.
- `setup <host>`: run configured setup commands on the remote host.
- `exec <host> <command>`: sync and run a short foreground command.
- `run <host> --name <run_id> <command>`: sync and launch a remote `tmux` job,
  or submit a `gpu-sbatch` job for `scheduler = "slurm"` hosts.
- `logs <host> <run_id>`: print or follow a remote run log.
- `status <host>`: list remote `tmux` sessions or Slurm jobs.
- `pull <host>`: pull configured result folders into `remote_results/`.
- `shell <host>`: open an interactive shell in the remote project directory.

## Remote Requirements

The remote server needs:

- SSH access.
- `rsync`.
- `tmux` for long-running jobs on plain SSH hosts.
- `gpu-sbatch` and Slurm commands for Slurm hosts.
- Any project-specific runtime such as Python, conda, uv, CUDA, or system
  libraries.

Keep datasets, model checkpoints, and large outputs on the remote machine. Add
those paths to `sync.exclude` so they are not copied back and forth with source
code.
